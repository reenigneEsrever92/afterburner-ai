use std::{
    collections::HashMap,
    ops::Deref,
    sync::{Mutex, OnceLock},
};

use afterburner_core::error::Error;
use afterburner_core::prelude::*;
use tracing::debug;
use wgpu::{
    util::{BufferInitDescriptor, DeviceExt},
    Buffer, BufferDescriptor, BufferUsages, Features, Limits, PipelineCompilationOptions,
};

pub mod argmax;
pub mod attention;
pub mod attention_cached;
pub mod batch_norm;
pub mod channel_normalize;
pub mod conv1d;
pub mod conv2d;
pub mod convert;
pub mod elementwise;
pub mod gated_delta;
pub mod gather;
pub mod leaky_relu;
pub mod matmul;
pub mod max;
pub mod maxpool2d;
pub mod min;
pub mod normalize;
pub mod prelude;
pub mod range_normalize;
pub mod reshape;
pub mod rms_norm;
pub mod rope;
pub mod sigmoid;
pub mod silu;
pub mod softmax;

const SHADER: &[u8] = include_bytes!(env!("afterburner_shaders.spv"));

static BACKEND: Mutex<Option<RustGpuBackend>> = Mutex::new(None);

#[derive(Debug)]
pub struct RustGpuBackend {
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    shader: wgpu::ShaderModule,
    buffers: HashMap<usize, Buffer>,
}

impl RustGpuBackend {
    pub fn create_buffer(&mut self, id: usize, size: usize) -> Result<(), Error> {
        let aligned_size = (size + 3) & !3;
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(&format!("Compute Buffer [ id = {id} ]")),
            usage: BufferUsages::COPY_SRC | BufferUsages::UNIFORM | BufferUsages::STORAGE,
            size: aligned_size as u64,
            mapped_at_creation: false,
        });

        self.buffers.insert(id, buffer);

        Ok(())
    }

    pub fn create_buffer_init<T: Clone>(&mut self, id: usize, data: Vec<T>) -> Result<(), Error> {
        let contents = cast_slice(data.as_slice());
        let raw_len = contents.len();
        let aligned_len = (raw_len + 3) & !3;
        let padded = if aligned_len > raw_len {
            let mut v = Vec::with_capacity(aligned_len);
            v.extend_from_slice(contents);
            v.resize(aligned_len, 0);
            v
        } else {
            contents.to_vec()
        };

        let buffer = self.device.create_buffer_init(&BufferInitDescriptor {
            label: Some(&format!("Compute Buffer [ id = {id} ]")),
            usage: BufferUsages::COPY_SRC | BufferUsages::UNIFORM | BufferUsages::STORAGE,
            contents: &padded,
        });

        self.buffers.insert(id, buffer);

        Ok(())
    }

    pub fn read_buffer<const D: usize, T: Clone>(
        &mut self,
        t: &Tensor<RustGpu, D, T>,
    ) -> Result<Vec<T>, Error> {
        // Ensure buffer size is aligned to COPY_BUFFER_ALIGNMENT (4 bytes)
        let raw_size = t.size() as u64;
        let aligned_size = (raw_size + 3) & !3; // Round up to next multiple of 4

        let output_buffer = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: aligned_size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let tensor_buffer = self
            .buffers
            .get(&t.id)
            .ok_or_else(|| Error::InvalidParameter)?;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        encoder.copy_buffer_to_buffer(tensor_buffer, 0, &output_buffer, 0, aligned_size);

        self.queue.submit([encoder.finish()]);

        let buffer_slice = output_buffer.slice(..);

        buffer_slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());

        self.device.poll(wgpu::Maintain::Wait);

        let buffer_view = buffer_slice.get_mapped_range();
        let data = buffer_view.deref();
        // Only take the actual data size, not the aligned size
        let result = cast_slice(&data[..raw_size as usize]).to_vec();

        Ok(result)
    }

    pub fn delete_buffer(&mut self, id: usize) {
        self.buffers.remove(&id);
    }

    pub fn run_shader(&mut self, entry_point: &str, buffer1_id: usize, output_buffer_id: usize) {
        let buffer_1 = self.buffers.get(&buffer1_id).unwrap();
        let output_buffer = self.buffers.get(&output_buffer_id).unwrap();

        let bind_group_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                            },
                        },
                    ],
                });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer_1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });

        let compute_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Compute Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    compilation_options: PipelineCompilationOptions::default(),
                    cache: None,
                });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());

            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.set_pipeline(&compute_pipeline);
            // For simple shader operations, use 1 byte element size to ensure dispatch happens
            self.safe_dispatch_workgroups(&mut cpass, output_buffer_id, 1);
        }

        self.queue.submit(Some(encoder.finish()));
    }

    pub fn run_shader_with_params<T>(
        &mut self,
        entry_point: &str,
        buffer1_id: usize,
        output_buffer_id: usize,
        params: T,
    ) {
        let buffer_1 = self.buffers.get(&buffer1_id).unwrap();
        let output_buffer = self.buffers.get(&output_buffer_id).unwrap();

        let bind_group_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                            },
                        },
                    ],
                });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer_1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[wgpu::PushConstantRange {
                    stages: wgpu::ShaderStages::COMPUTE,
                    range: 0..std::mem::size_of::<T>() as u32,
                }],
            });

        let compute_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Compute Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    compilation_options: PipelineCompilationOptions::default(),
                    cache: None,
                });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());

            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.set_pipeline(&compute_pipeline);
            cpass.set_push_constants(0, cast_struct(&params));
            // Use 1 byte element size to ensure dispatch happens
            self.safe_dispatch_workgroups(&mut cpass, output_buffer_id, 1);
        }

        self.queue.submit(Some(encoder.finish()));
    }

    pub fn run_shader_2<T>(
        &mut self,
        entry_point: &str,
        buffer1_id: usize,
        buffer2_id: usize,
        output_buffer_id: usize,
        params: T,
    ) {
        self.run_shader_2_inner(
            entry_point,
            buffer1_id,
            buffer2_id,
            output_buffer_id,
            params,
            None,
        );
    }

    /// Like [`Self::run_shader_2`], but dispatches exactly `elements` threads
    /// instead of deriving the count from the output buffer size.
    ///
    /// Useful when a thread writes more than one output element, e.g. a
    /// recurrence that produces a whole sequence column per thread.
    pub fn run_shader_2_counted<T>(
        &mut self,
        entry_point: &str,
        buffer1_id: usize,
        buffer2_id: usize,
        output_buffer_id: usize,
        params: T,
        elements: usize,
    ) {
        self.run_shader_2_inner(
            entry_point,
            buffer1_id,
            buffer2_id,
            output_buffer_id,
            params,
            Some(elements),
        );
    }

    fn run_shader_2_inner<T>(
        &mut self,
        entry_point: &str,
        buffer1_id: usize,
        buffer2_id: usize,
        output_buffer_id: usize,
        params: T,
        count: Option<usize>,
    ) {
        let buffer_1 = self.buffers.get(&buffer1_id).unwrap();
        let buffer_2 = self.buffers.get(&buffer2_id).unwrap();
        let output_buffer = self.buffers.get(&output_buffer_id).unwrap();

        let bind_group_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                            },
                        },
                    ],
                });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer_1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffer_2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[wgpu::PushConstantRange {
                    stages: wgpu::ShaderStages::COMPUTE,
                    range: 0..std::mem::size_of::<T>() as u32,
                }],
            });

        let compute_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Compute Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    compilation_options: PipelineCompilationOptions::default(),
                    cache: None,
                });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());

            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.set_pipeline(&compute_pipeline);
            cpass.set_push_constants(0, cast_struct(&params));

            match count {
                Some(elements) => self.dispatch_elements(&mut cpass, elements),
                None => self.safe_dispatch_workgroups(
                    &mut cpass,
                    output_buffer_id,
                    std::mem::size_of::<f32>(),
                ),
            }
        }

        self.queue.submit(Some(encoder.finish()));
    }

    pub fn run_shader_3<T>(
        &mut self,
        entry_point: &str,
        buffer1_id: usize,
        buffer2_id: usize,
        buffer3_id: usize,
        output_buffer_id: usize,
        params: T,
    ) {
        let buffer_1 = self.buffers.get(&buffer1_id).unwrap();
        let buffer_2 = self.buffers.get(&buffer2_id).unwrap();
        let buffer_3 = self.buffers.get(&buffer3_id).unwrap();
        let output_buffer = self.buffers.get(&output_buffer_id).unwrap();

        let bind_group_layout =
            self.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: None,
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                            },
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            count: None,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                has_dynamic_offset: false,
                                min_binding_size: None,
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                            },
                        },
                    ],
                });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer_1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buffer_2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffer_3.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[wgpu::PushConstantRange {
                    stages: wgpu::ShaderStages::COMPUTE,
                    range: 0..std::mem::size_of::<T>() as u32,
                }],
            });

        let compute_pipeline =
            self.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Compute Pipeline"),
                    layout: Some(&pipeline_layout),
                    module: &self.shader,
                    entry_point: Some(entry_point),
                    compilation_options: PipelineCompilationOptions::default(),
                    cache: None,
                });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        {
            let mut cpass = encoder.begin_compute_pass(&Default::default());

            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.set_pipeline(&compute_pipeline);
            cpass.set_push_constants(0, cast_struct(&params));

            self.safe_dispatch_workgroups(&mut cpass, output_buffer_id, std::mem::size_of::<f32>());
        }

        self.queue.submit(Some(encoder.finish()));
    }
}

impl RustGpuBackend {
    fn safe_dispatch_workgroups(
        &self,
        cpass: &mut wgpu::ComputePass,
        output_buffer_id: usize,
        element_size: usize,
    ) {
        let data_size = self
            .buffers
            .get(&output_buffer_id)
            .map(|b| b.size())
            .unwrap_or(0) as usize;
        let elements = if data_size > 0 {
            data_size / element_size
        } else {
            1
        };
        self.dispatch_elements(cpass, elements);
    }

    /// Dispatch exactly `elements` threads (rounded up to whole workgroups),
    /// independent of the output buffer size. Used by kernels whose thread count
    /// is smaller than their output, such as a recurrence that writes a whole
    /// sequence column per thread.
    fn dispatch_elements(&self, cpass: &mut wgpu::ComputePass, elements: usize) {
        let workgroups = (elements + 63) / 64; // 64 threads per workgroup, round up

        debug!(
            "Dispatch info: elements={}, workgroups={}",
            elements, workgroups
        );

        // GPU limit is 65535 workgroups per dimension, use 2D dispatch if needed
        let max_workgroups = 65535u32;
        let (x_workgroups, y_workgroups) = if workgroups <= max_workgroups as usize {
            (workgroups as u32, 1)
        } else {
            let x = max_workgroups;
            let y = ((workgroups + max_workgroups as usize - 1) / max_workgroups as usize) as u32;
            (x, y)
        };

        debug!(
            "Dispatching workgroups: x={}, y={}, z=1",
            x_workgroups, y_workgroups
        );

        cpass.dispatch_workgroups(x_workgroups, y_workgroups, 1);
    }
}

#[inline]
fn cast_slice<T, R: Sized>(data: &[T]) -> &[R] {
    let ptr = data.as_ptr() as *mut R;
    let size = std::mem::size_of_val(data);
    unsafe { std::slice::from_raw_parts_mut(ptr, size / std::mem::size_of::<R>()) }
}

#[inline]
fn cast_struct<T>(data: &T) -> &[u8] {
    let ptr = data as *const T as *const u8;
    let size = std::mem::size_of::<T>();
    unsafe { std::slice::from_raw_parts(ptr, size) }
}

pub struct RustGpuBuilder;

#[derive(Debug, Clone)]
pub struct RustGpu {}

impl Backend for RustGpu {
    fn read_tensor<const D: usize, T: Clone>(t: &Tensor<Self, D, T>) -> Vec<T> {
        let data = {
            let lock_result = BACKEND.lock();
            let mut lock = match lock_result {
                Ok(lock) => lock,
                Err(poisoned) => {
                    eprintln!("Warning: RustGpu backend mutex was poisoned, recovering...");
                    poisoned.into_inner()
                }
            };

            if let Some(backend) = lock.as_mut() {
                backend.read_buffer(t).unwrap_or_else(|e| {
                    eprintln!(
                        "Warning: Failed to read buffer: {:?}, returning empty vec",
                        e
                    );
                    Vec::new()
                })
            } else {
                eprintln!("Warning: RustGpu backend has not been initialized, returning empty vec");
                Vec::new()
            }
        };

        data
    }

    fn new_tensor<const D: usize, T: Clone>(shape: Shape<D>, data: Vec<T>) -> Tensor<Self, D, T> {
        let lock_result = BACKEND.lock();
        let mut lock = match lock_result {
            Ok(lock) => lock,
            Err(poisoned) => {
                // If the mutex is poisoned, recover from it
                eprintln!("Warning: RustGpu backend mutex was poisoned, recovering...");
                poisoned.into_inner()
            }
        };

        if let Some(backend) = lock.as_mut() {
            let tensor = Tensor::create(shape);

            backend.create_buffer_init(tensor.id, data).unwrap();

            tensor
        } else {
            panic!("RustGpu backend has not been initialized call init() first!");
        }
    }

    fn delete_tensor<const D: usize, T: Clone>(t: &mut Tensor<Self, D, T>) {
        let lock_result = BACKEND.lock();
        let mut lock = match lock_result {
            Ok(lock) => lock,
            Err(poisoned) => {
                // If the mutex is poisoned, recover from it
                eprintln!("Warning: RustGpu backend mutex was poisoned, recovering...");
                poisoned.into_inner()
            }
        };

        if let Some(backend) = lock.as_mut() {
            backend.delete_buffer(t.id);
        } else {
            eprintln!("Warning: RustGpu backend has not been initialized, cannot delete tensor");
        }
    }

    fn move_tensor<const D: usize, T: Clone, const D2: usize>(
        t: Tensor<Self, D, T>,
        shape: Shape<D2>,
    ) -> Tensor<Self, D2, T> {
        let mut lock = BACKEND.lock().unwrap();

        if let Some(_backend) = lock.as_mut() {
            let mut tensor = Tensor::create(shape);

            tensor.id = t.id;

            // forget the old tensor, otherwise it will be deleted when the old tensor is dropped
            std::mem::forget(t);

            tensor
        } else {
            panic!("RustGpu backend has not been initialized call init() first!");
        }
    }
}

/// OnceLock ensures the GPU backend is only initialized once, even when called
/// from multiple threads simultaneously (e.g. when running parallel tests).
static INIT: OnceLock<()> = OnceLock::new();

pub fn init() {
    INIT.get_or_init(|| {
        let backend = smol::block_on(async move {
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..Default::default()
            });

            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .unwrap();

            let adapter_limits = adapter.limits();
            let (device, queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        required_features: Features::PUSH_CONSTANTS
                            | Features::SPIRV_SHADER_PASSTHROUGH,
                        required_limits: Limits {
                            max_push_constant_size: 256,
                            // The wgpu default (256 MiB) is far too small for LLM
                            // weight tensors. Request up to the adapter's maximum.
                            max_buffer_size: adapter_limits.max_buffer_size,
                            // Bindings also have their own per-binding cap (128 MiB
                            // by default), which an LLM embedding table or
                            // `lm_head` exceeds on its own.
                            max_storage_buffer_binding_size: adapter_limits
                                .max_storage_buffer_binding_size,
                            max_uniform_buffer_binding_size: adapter_limits
                                .max_uniform_buffer_binding_size,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    None,
                )
                .await
                .unwrap();

            let shader = unsafe {
                device.create_shader_module_spirv(&wgpu::ShaderModuleDescriptorSpirV {
                    label: Some("Shader"),
                    source: wgpu::util::make_spirv_raw(SHADER),
                })
            };

            RustGpuBackend {
                adapter,
                device,
                queue,
                shader,
                buffers: HashMap::new(),
            }
        });

        let lock_result = BACKEND.lock();
        let mut lock = match lock_result {
            Ok(lock) => lock,
            Err(poisoned) => {
                eprintln!("Warning: RustGpu backend mutex was poisoned during init, recovering...");
                poisoned.into_inner()
            }
        };
        *lock = Some(backend);
    });
}

pub fn run_with_backend<T>(func: impl FnOnce(&mut RustGpuBackend) -> T) -> T {
    let lock_result = BACKEND.lock();
    let mut lock = match lock_result {
        Ok(lock) => lock,
        Err(poisoned) => {
            // If the mutex is poisoned, recover from it
            eprintln!("Warning: RustGpu backend mutex was poisoned, recovering...");
            poisoned.into_inner()
        }
    };

    if let Some(backend) = lock.as_mut() {
        func(backend)
    } else {
        panic!("RustGpu backend has not been initialized call init() first!");
    }
}

#[cfg(test)]
mod test {
    use crate::prelude::*;

    #[test]
    fn test_create_tensor() {
        init();
        let tensor: Tensor<RustGpu, 4, f32> = Tensor::from([[[[1.0f32]]]]);
        assert_eq!(&tensor.to_vec(), &[1.0f32]);
    }
}

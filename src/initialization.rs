use crate::{feature_info::with_feature_info, nvsdk_ngx::*};
use ash::{
    Entry,
    vk::{
        self, BaseInStructure, DeviceCreateInfo, PhysicalDevice,
        PhysicalDeviceBufferDeviceAddressFeatures, PhysicalDeviceBufferDeviceAddressFeaturesEXT,
        PhysicalDeviceFeatures2, StructureType,
    },
};
use std::{ffi::CStr, ptr, slice};
use uuid::Uuid;
use wgpu::{
    Adapter, Device, DeviceDescriptor, Instance, InstanceDescriptor, Limits, Queue,
    RequestDeviceError,
    hal::{
        DeviceError, InstanceError,
        api::Vulkan,
        vulkan::{CreateDeviceCallbackArgs, CreateInstanceCallbackArgs},
    },
};

/// Creates a wgpu [`Instance`] with the extensions required for DLSS.
///
/// If the current system does not support a given feature, it will set the corresponding variable in `feature_support` to false.
pub fn create_instance(
    project_id: Uuid,
    instance_descriptor: &InstanceDescriptor,
    feature_support: &mut FeatureSupport,
) -> Result<Instance, InitializationError> {
    unsafe {
        let mut result = Ok(());
        let raw_instance = wgpu::hal::vulkan::Instance::init_with_callback(
            &wgpu::hal::InstanceDescriptor {
                name: "wgpu",
                flags: instance_descriptor.flags,
                memory_budget_thresholds: instance_descriptor.memory_budget_thresholds,
                backend_options: instance_descriptor.backend_options.clone(),
                telemetry: None,
                display: None,
            },
            Some(Box::new(|mut args| {
                result = register_instance_extensions(project_id, &mut args, feature_support);
            })),
        )?;
        result?;

        Ok(Instance::from_hal::<Vulkan>(raw_instance))
    }
}

/// Call this inside of [`wgpu::hal::vulkan::Instance::init_with_callback`] to register wgpu instance extensions
/// necessary for DLSS.
pub fn register_instance_extensions(
    project_id: Uuid,
    args: &mut CreateInstanceCallbackArgs,
    feature_support: &mut FeatureSupport,
) -> Result<(), RegisterInstanceExtensionsError> {
    let mut result = Ok(());
    match required_instance_extensions(
        project_id,
        NVSDK_NGX_Feature_NVSDK_NGX_Feature_SuperSampling,
        args.entry,
    ) {
        Ok((extensions, true)) => add_extensions(args.extensions, extensions),
        Ok((_, false)) => feature_support.super_resolution_supported = false,
        Err(err) => result = Err(err),
    };
    match required_instance_extensions(
        project_id,
        NVSDK_NGX_Feature_NVSDK_NGX_Feature_RayReconstruction,
        args.entry,
    ) {
        Ok((extensions, true)) => add_extensions(args.extensions, extensions),
        Ok((_, false)) => feature_support.ray_reconstruction_supported = false,
        Err(err) => result = Err(err),
    };
    result
}

/// Creates a wgpu [`Device`] and [`Queue`] with the extensions required for DLSS.
///
/// If the current system does not support a given feature, it will set the corresponding variable in `feature_support` to false.
///
/// The provided [`Adapter`] must be using the Vulkan backend.
pub fn request_device(
    project_id: Uuid,
    adapter: &Adapter,
    device_descriptor: &DeviceDescriptor,
    feature_support: &mut FeatureSupport,
    limits: Option<Limits>,
) -> Result<(Device, Queue), InitializationError> {
    unsafe {
        let raw_adapter = adapter
            .as_hal::<Vulkan>()
            .ok_or(InitializationError::UnsupportedBackend)?;
        let mut result = Ok(());
        let open_device = raw_adapter.open_with_callback(
            device_descriptor.required_features,
            &limits.unwrap_or(adapter.limits()),
            &device_descriptor.memory_hints,
            Some(Box::new(|mut args| {
                result = register_device_extensions(
                    project_id,
                    &mut args,
                    &raw_adapter,
                    feature_support,
                );
            })),
        )?;
        result?;

        Ok(adapter.create_device_from_hal::<Vulkan>(open_device, device_descriptor)?)
    }
}

/// Call this inside of [`wgpu::hal::vulkan::Adapter::open_with_callback`] to register wgpu device extensions
/// necessary for DLSS.
pub fn register_device_extensions(
    project_id: Uuid,
    args: &mut CreateDeviceCallbackArgs,
    raw_adapter: &wgpu::hal::vulkan::Adapter,
    feature_support: &mut FeatureSupport,
) -> Result<(), RegisterInstanceExtensionsError> {
    let raw_instance = raw_adapter.shared_instance().raw_instance();
    let raw_physical_device = raw_adapter.raw_physical_device();
    let mut result = Ok(());

    let extension_count = args.extensions.len();

    match required_device_extensions(
        project_id,
        NVSDK_NGX_Feature_NVSDK_NGX_Feature_SuperSampling,
        raw_adapter,
        raw_instance.handle(),
        raw_physical_device,
    ) {
        Ok((extensions, true)) => add_extensions(args.extensions, extensions),
        Ok((_, false)) => feature_support.super_resolution_supported = false,
        Err(err) => result = Err(err),
    };

    match required_device_extensions(
        project_id,
        NVSDK_NGX_Feature_NVSDK_NGX_Feature_RayReconstruction,
        raw_adapter,
        raw_instance.handle(),
        raw_physical_device,
    ) {
        Ok((extensions, true)) => add_extensions(args.extensions, extensions),
        Ok((_, false)) => feature_support.ray_reconstruction_supported = false,
        Err(err) => result = Err(err),
    };

    enable_ngx_device_features(
        args,
        extension_count,
        raw_instance,
        raw_physical_device,
        feature_support,
    );

    result
}

/// NGX only reports the device extensions it needs, not the matching device features.
/// We need to also enable the features for the extensions NGX added, from `first_ngx_extension` on.
fn enable_ngx_device_features(
    args: &mut CreateDeviceCallbackArgs,
    first_ngx_extension: usize,
    raw_instance: &ash::Instance,
    raw_physical_device: PhysicalDevice,
    feature_support: &mut FeatureSupport,
) {
    let khr = ash::khr::buffer_device_address::NAME;
    let ext = ash::ext::buffer_device_address::NAME;

    // Enabling both buffer device address extensions is invalid. KHR replaces EXT, so if KHR is already in the
    // list (e.g. wgpu enabled it), drop the EXT one NGX asked for.
    if args.extensions.contains(&khr) {
        remove_ngx_extension(args, first_ngx_extension, ext);
    }

    // Whoever added an extension owns its feature, so only handle the ones NGX added
    let added_by_ngx = &args.extensions[first_ngx_extension..];
    let (extension, supported) = if added_by_ngx.contains(&khr) {
        let mut features = PhysicalDeviceBufferDeviceAddressFeatures::default();
        query_features(raw_instance, raw_physical_device, &mut features);
        (khr, features.buffer_device_address == vk::TRUE)
    } else if added_by_ngx.contains(&ext) {
        let mut features = PhysicalDeviceBufferDeviceAddressFeaturesEXT::default();
        query_features(raw_instance, raw_physical_device, &mut features);
        (ext, features.buffer_device_address == vk::TRUE)
    } else {
        return;
    };

    if !supported {
        // DLSS can't run without the feature, and wgpu would use the extension's device addresses anyway
        // if it's enabled, so take it out again
        remove_ngx_extension(args, first_ngx_extension, extension);
        feature_support.super_resolution_supported = false;
        feature_support.ray_reconstruction_supported = false;
        return;
    }

    if chains_buffer_device_address_features(args.create_info) {
        return;
    }
    if extension == khr {
        chain_device_features(
            args,
            PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true),
        );
    } else {
        chain_device_features(
            args,
            PhysicalDeviceBufferDeviceAddressFeaturesEXT::default().buffer_device_address(true),
        );
    }
}

/// Removes `extension` from the extensions NGX added, if it's there.
fn remove_ngx_extension(
    args: &mut CreateDeviceCallbackArgs,
    first_ngx_extension: usize,
    extension: &CStr,
) {
    if let Some(i) = args.extensions[first_ngx_extension..]
        .iter()
        .position(|added| *added == extension)
    {
        args.extensions.remove(first_ngx_extension + i);
    }
}

/// Whether the pNext chain already has a struct that can enable `bufferDeviceAddress`.
fn chains_buffer_device_address_features(create_info: &DeviceCreateInfo) -> bool {
    let feature_structs = [
        StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT,
        StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    ];
    let mut next = create_info.p_next.cast::<BaseInStructure>();
    while let Some(structure) = unsafe { next.as_ref() } {
        if feature_structs.contains(&structure.s_type) {
            return true;
        }
        next = structure.p_next;
    }
    false
}

/// Adds extensions that aren't already in the list (SR and RR can request the same ones).
fn add_extensions(list: &mut Vec<&'static CStr>, extensions: impl Iterator<Item = &'static CStr>) {
    for extension in extensions {
        if !list.contains(&extension) {
            list.push(extension);
        }
    }
}

fn query_features<T: ash::vk::ExtendsPhysicalDeviceFeatures2>(
    raw_instance: &ash::Instance,
    raw_physical_device: PhysicalDevice,
    features: &mut T,
) {
    let mut features2 = PhysicalDeviceFeatures2::default().push_next(features);
    unsafe { raw_instance.get_physical_device_features2(raw_physical_device, &mut features2) };
}

fn chain_device_features<T: ash::vk::ExtendsDeviceCreateInfo + 'static>(
    args: &mut CreateDeviceCallbackArgs,
    features: T,
) {
    // The pNext chain must outlive this callback, so leak a small struct to keep it alive
    let features = Box::leak(Box::new(features));
    *args.create_info = std::mem::take(args.create_info).push_next(features);
}

fn required_instance_extensions(
    project_id: Uuid,
    feature_id: NVSDK_NGX_Feature,
    entry: &Entry,
) -> Result<(impl Iterator<Item = &'static CStr>, bool), RegisterInstanceExtensionsError> {
    with_feature_info(project_id, feature_id, |feature_info| unsafe {
        // Get required extension names
        let mut required_extensions = ptr::null_mut();
        let mut required_extension_count = 0;
        check_ngx_result(NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(
            feature_info,
            &mut required_extension_count,
            &mut required_extensions,
        ))?;
        let required_extensions =
            slice::from_raw_parts(required_extensions, required_extension_count as usize);
        let required_extensions = required_extensions
            .iter()
            .map(|extension| CStr::from_ptr(extension.extension_name.as_ptr()));

        // Check that the required extensions are supported
        let supported_extensions = entry.enumerate_instance_extension_properties(None)?;
        let extensions_supported = required_extensions.clone().all(|required_extension| {
            supported_extensions
                .iter()
                .any(|extension| extension.extension_name_as_c_str() == Ok(required_extension))
        });

        Ok((required_extensions, extensions_supported))
    })
}

fn required_device_extensions(
    project_id: Uuid,
    feature_id: NVSDK_NGX_Feature,
    raw_adapter: &wgpu::hal::vulkan::Adapter,
    raw_instance: ash::vk::Instance,
    raw_physical_device: PhysicalDevice,
) -> Result<(impl Iterator<Item = &'static CStr>, bool), RegisterInstanceExtensionsError> {
    with_feature_info(project_id, feature_id, |feature_info| unsafe {
        // Get required extension names
        let mut required_extensions = ptr::null_mut();
        let mut required_extension_count = 0;
        check_ngx_result(NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(
            raw_instance,
            raw_physical_device,
            feature_info,
            &mut required_extension_count,
            &mut required_extensions,
        ))?;
        let required_extensions =
            slice::from_raw_parts(required_extensions, required_extension_count as usize);
        let required_extensions = required_extensions
            .iter()
            .map(|extension| CStr::from_ptr(extension.extension_name.as_ptr()));

        // Check that the required extensions are supported
        let extensions_supported = required_extensions.clone().all(|required_extension| {
            raw_adapter
                .physical_device_capabilities()
                .supports_extension(required_extension)
        });

        Ok((required_extensions, extensions_supported))
    })
}

/// Which DLSS features are supported on the current system.
pub struct FeatureSupport {
    /// DLSS Super Resolution (DLSS) is supported.
    pub super_resolution_supported: bool,
    /// DLSS Ray Reconstruction (DLSS-RR) is supported.
    pub ray_reconstruction_supported: bool,
}

impl Default for FeatureSupport {
    fn default() -> Self {
        Self {
            super_resolution_supported: true,
            ray_reconstruction_supported: true,
        }
    }
}

/// Error returned by [`request_device`].
#[derive(thiserror::Error, Debug)]
pub enum InitializationError {
    #[error(transparent)]
    InstanceError(#[from] InstanceError),
    #[error(transparent)]
    RequestDeviceError(#[from] RequestDeviceError),
    #[error(transparent)]
    DeviceError(#[from] DeviceError),
    #[error(transparent)]
    VulkanError(#[from] ash::vk::Result),
    #[error(transparent)]
    DlssError(#[from] DlssError),
    #[error("Provided adapter is not using the Vulkan backend")]
    UnsupportedBackend,
}

/// Error returned by [`register_instance_extensions`].
#[derive(thiserror::Error, Debug)]
pub enum RegisterInstanceExtensionsError {
    #[error(transparent)]
    VulkanError(#[from] ash::vk::Result),
    #[error(transparent)]
    DlssError(#[from] DlssError),
}

impl From<RegisterInstanceExtensionsError> for InitializationError {
    fn from(value: RegisterInstanceExtensionsError) -> Self {
        match value {
            RegisterInstanceExtensionsError::VulkanError(err) => {
                InitializationError::VulkanError(err)
            }
            RegisterInstanceExtensionsError::DlssError(dlss_error) => {
                InitializationError::DlssError(dlss_error)
            }
        }
    }
}

use crate::{
    feature::{LockedSdk, PendingReleases},
    feature_info::with_feature_info,
    nvsdk_ngx::*,
};
use std::{
    ptr,
    sync::{Arc, Mutex},
    thread,
};
use uuid::Uuid;
use wgpu::{Device, hal::api::Vulkan};

/// Application-wide DLSS object.
pub struct DlssSdk {
    pub(crate) parameters: *mut NVSDK_NGX_Parameter,
    device: Device,
    pub(crate) pending_releases: Arc<PendingReleases>,
}

impl DlssSdk {
    /// Creates the DLSS SDK.
    ///
    /// This should be done once per application.
    pub fn new(project_id: Uuid, device: Device) -> Result<Arc<Mutex<Self>>, DlssError> {
        check_for_updates(project_id);

        let mut parameters = ptr::null_mut();
        unsafe {
            let hal_device = device.as_hal::<Vulkan>().unwrap();
            let shared_instance = hal_device.shared_instance();
            let raw_instance = shared_instance.raw_instance();

            with_feature_info(project_id, Default::default(), |feature_info| {
                check_ngx_result(NVSDK_NGX_VULKAN_Init_with_ProjectID(
                    feature_info.Identifier.v.ProjectDesc.ProjectId,
                    NVSDK_NGX_EngineType_NVSDK_NGX_ENGINE_TYPE_CUSTOM,
                    feature_info.Identifier.v.ProjectDesc.EngineVersion,
                    feature_info.ApplicationDataPath,
                    raw_instance.handle(),
                    hal_device.raw_physical_device(),
                    hal_device.raw_device().handle(),
                    shared_instance.entry().static_fn().get_instance_proc_addr,
                    raw_instance.fp_v1_0().get_device_proc_addr,
                    feature_info.FeatureInfo,
                    NVSDK_NGX_Version_NVSDK_NGX_Version_API,
                ))
            })?;

            check_ngx_result(NVSDK_NGX_VULKAN_GetCapabilityParameters(&mut parameters))?;

            let mut dlss_supported = 0;
            let result = check_ngx_result(NVSDK_NGX_Parameter_GetI(
                parameters,
                NVSDK_NGX_Parameter_SuperSampling_Available.as_ptr().cast(),
                &mut dlss_supported,
            ));
            if result.is_err() {
                check_ngx_result(NVSDK_NGX_VULKAN_DestroyParameters(parameters))?;
                result?;
            }
            if dlss_supported == 0 {
                check_ngx_result(NVSDK_NGX_VULKAN_DestroyParameters(parameters))?;
                return Err(DlssError::FeatureNotSupported);
            }
        }

        Ok(Arc::new(Mutex::new(Self {
            parameters,
            device,
            pending_releases: Arc::default(),
        })))
    }

    /// Returns the number of bytes of VRAM allocated by all DLSS features.
    pub fn get_vram_allocated_bytes(sdk: &Arc<Mutex<Self>>) -> Result<u64, DlssError> {
        let sdk = LockedSdk::lock(sdk);

        let super_resolution_bytes = get_feature_vram_allocated_bytes(
            &sdk,
            NVSDK_NGX_Parameter_SuperSampling_Available,
            NGX_DLSS_GET_STATS,
        )?;
        let ray_reconstruction_bytes = get_feature_vram_allocated_bytes(
            &sdk,
            NVSDK_NGX_Parameter_SuperSamplingDenoising_Available,
            NGX_DLSSD_GET_STATS,
        )?;

        Ok(super_resolution_bytes + ray_reconstruction_bytes)
    }

    /// Releases the features waiting in the queue.
    pub(crate) fn release_pending_features(&mut self) {
        for feature in self.pending_releases.take() {
            feature.release(self);
        }
    }
}

/// Returns the number of bytes of VRAM allocated by one DLSS feature type.
///
/// Only queries the stats if NGX reports the feature available. If the feature is unavailable, return 0 bytes.
fn get_feature_vram_allocated_bytes(
    sdk: &LockedSdk,
    available_parameter: &[u8],
    get_stats: unsafe extern "C" fn(*mut NVSDK_NGX_Parameter, *mut u64) -> NVSDK_NGX_Result,
) -> Result<u64, DlssError> {
    let mut available = 0;
    let reported = check_ngx_result(unsafe {
        NVSDK_NGX_Parameter_GetI(
            sdk.parameters(),
            available_parameter.as_ptr().cast(),
            &mut available,
        )
    })
    .is_ok();
    if !reported || available == 0 {
        return Ok(0);
    }

    let mut vram_allocated_bytes = 0;
    check_ngx_result(unsafe { get_stats(sdk.parameters(), &mut vram_allocated_bytes) })?;
    Ok(vram_allocated_bytes)
}

fn check_for_updates(project_id: Uuid) {
    thread::spawn(move || {
        with_feature_info(
            project_id,
            NVSDK_NGX_Feature_NVSDK_NGX_Feature_SuperSampling,
            |feature_info| unsafe {
                NVSDK_NGX_UpdateFeature(&feature_info.Identifier, feature_info.FeatureID);
            },
        );
        with_feature_info(
            project_id,
            NVSDK_NGX_Feature_NVSDK_NGX_Feature_RayReconstruction,
            |feature_info| unsafe {
                NVSDK_NGX_UpdateFeature(&feature_info.Identifier, feature_info.FeatureID);
            },
        );
    });
}

impl Drop for DlssSdk {
    fn drop(&mut self) {
        // Every feature holds a reference to the SDK, and a feature's last reference only drops once the GPU
        // has finished all of its work, so no DLSS work is in flight here and every feature is released or
        // pending.
        self.release_pending_features();

        // This can run inside a wgpu callback or while the queue is dropped, where panicking would unwind
        // through wgpu. After device loss there is nothing left to clean up, so ignore failures.
        unsafe {
            let hal_device = self.device.as_hal::<Vulkan>().unwrap();
            let _ = check_ngx_result(NVSDK_NGX_VULKAN_DestroyParameters(self.parameters));
            let _ = check_ngx_result(NVSDK_NGX_VULKAN_Shutdown1(hal_device.raw_device().handle()));
        }
    }
}

// Not Sync: NGX isn't thread safe, so the SDK is only shared through its mutex
unsafe impl Send for DlssSdk {}

use crate::{DlssSdk, nvsdk_ngx::*};
use std::{
    mem,
    sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError},
};
use wgpu::{CommandEncoder, TextureView};

/// The SDK, locked for NGX calls. Locking releases every feature queued for release up to that point.
pub struct LockedSdk<'a> {
    guard: MutexGuard<'a, DlssSdk>,
    sdk: &'a Arc<Mutex<DlssSdk>>,
}

impl<'a> LockedSdk<'a> {
    /// Locks the SDK for NGX calls.
    pub fn lock(sdk: &'a Arc<Mutex<DlssSdk>>) -> Self {
        Self::new(sdk.lock().unwrap_or_else(PoisonError::into_inner), sdk)
    }

    /// Like [`Self::lock`], but returns `None` instead of blocking if the SDK is already locked.
    fn try_lock(sdk: &'a Arc<Mutex<DlssSdk>>) -> Option<Self> {
        match sdk.try_lock() {
            Ok(guard) => Some(Self::new(guard, sdk)),
            Err(TryLockError::Poisoned(err)) => Some(Self::new(err.into_inner(), sdk)),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    fn new(mut guard: MutexGuard<'a, DlssSdk>, sdk: &'a Arc<Mutex<DlssSdk>>) -> Self {
        guard.release_pending_features();
        Self { guard, sdk }
    }

    pub fn parameters(&self) -> *mut NVSDK_NGX_Parameter {
        self.guard.parameters
    }

    /// Takes ownership of a feature NGX just created.
    pub fn new_feature(&self, feature: *mut NVSDK_NGX_Handle) -> Arc<FeatureHandle> {
        Arc::new(FeatureHandle {
            feature: RawFeature(feature),
            sdk: Arc::clone(self.sdk),
            pending_releases: Arc::clone(&self.guard.pending_releases),
        })
    }
}

/// Features waiting to be released under the SDK lock.
#[derive(Default)]
pub struct PendingReleases(Mutex<Vec<RawFeature>>);

impl PendingReleases {
    fn push(&self, feature: RawFeature) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(feature);
    }

    pub fn take(&self) -> Vec<RawFeature> {
        mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

pub struct RawFeature(*mut NVSDK_NGX_Handle);

impl RawFeature {
    /// Releases the feature. `_sdk` proves the SDK is locked (or owned, while it's dropped).
    pub fn release(self, _sdk: &mut DlssSdk) {
        // This usually runs inside a wgpu callback, where panicking would unwind through wgpu. A failed release
        // (e.g. after device loss) leaves nothing to clean up, so ignore the result.
        let _ = check_ngx_result(unsafe { NVSDK_NGX_VULKAN_ReleaseFeature(self.0) });
    }
}

// SAFETY: the handle is only passed to NGX while holding the SDK lock
unsafe impl Send for RawFeature {}
unsafe impl Sync for RawFeature {}

/// A NGX feature.
pub struct FeatureHandle {
    feature: RawFeature,
    sdk: Arc<Mutex<DlssSdk>>,
    pending_releases: Arc<PendingReleases>,
}

impl FeatureHandle {
    /// Locks the SDK for NGX calls on this feature, and returns the raw feature handle to pass to them.
    pub fn lock(&self) -> (LockedSdk<'_>, *mut NVSDK_NGX_Handle) {
        (LockedSdk::lock(&self.sdk), self.feature.0)
    }

    /// Keeps the feature, and the texture views NGX reads or writes, alive until the GPU has finished the work
    /// recorded in `command_encoder`.
    pub fn keep_alive_until_done(
        self: &Arc<Self>,
        command_encoder: &CommandEncoder,
        texture_views: Vec<TextureView>,
    ) {
        let feature = Arc::clone(self);
        command_encoder.on_submitted_work_done(move || drop((feature, texture_views)));
    }
}

impl Drop for FeatureHandle {
    fn drop(&mut self) {
        // NGX is not thread safe, so the release happens under the SDK lock. Never block on it: this can run
        // inside a wgpu callback on a thread that already holds the lock.
        self.pending_releases.push(RawFeature(self.feature.0));
        // Locking releases every queued feature, including this one
        let _locked = LockedSdk::try_lock(&self.sdk);
    }
}

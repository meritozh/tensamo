//! Registry and shared Tensa lifecycle glue. Family modules supply the loader and routes.
#[cfg(any(feature = "gemma4", feature = "qwen4"))]
mod chat;
#[cfg(feature = "cohere-asr")]
mod cohere_asr;
#[cfg(feature = "gemma4")]
mod gemma4;
#[cfg(any(feature = "gemma4", feature = "qwen4"))]
mod protocol;
#[cfg(feature = "qwen4")]
mod qwen4;

#[cfg(any(feature = "gemma4", feature = "qwen4"))]
use crate::EngineStartConfig;
use crate::hub::ResolvedModel;
use std::{path::Path, sync::Arc};
use tensa_server::host::*;

type LoadModel = fn(&Adapter, Arc<tensa::DefaultBackend>) -> anyhow::Result<Box<dyn LoadedModel>>;

#[derive(Debug)]
pub struct Family {
    pub name: &'static str,
    group: &'static str,
    capability: ModelCapability,
    matches: fn(&str, &str) -> bool,
    pub aliases: &'static [&'static str],
    load: LoadModel,
    routes: fn(&Adapter, &HostRegistrationContext, &mut AdapterRegistration),
}

pub fn enabled_adapters() -> &'static [Family] {
    &[
        #[cfg(feature = "gemma4")]
        gemma4::FAMILY,
        #[cfg(feature = "qwen4")]
        qwen4::FAMILY,
        #[cfg(feature = "cohere-asr")]
        cohere_asr::FAMILY,
    ]
}

pub fn detect(arch: &str, id: &str) -> Option<&'static Family> {
    let arch = arch.to_ascii_lowercase();
    let id = id.to_ascii_lowercase();
    enabled_adapters().iter().find(|f| (f.matches)(&arch, &id))
}

#[derive(Clone, Debug)]
pub struct Adapter {
    pub id: String,
    pub aliases: Vec<String>,
    pub family: &'static Family,
    pub files: ResolvedModel,
    pub bytes: u64,
    #[cfg(any(feature = "gemma4", feature = "qwen4"))]
    pub config: Arc<EngineStartConfig>,
}

#[derive(Debug)]
struct Loader(Adapter, Backend);

impl ModelLoader for Loader {
    fn load(&self, desc: &ModelDescriptor) -> Result<Box<dyn LoadedModel>, RuntimeError> {
        (self.0.family.load)(&self.0, self.1.device()).map_err(|e| RuntimeError::LoadFailed {
            id: desc.id.clone(),
            reason: format!("{e:#}"),
        })
    }
}

impl ModelAdapter for Adapter {
    fn id(&self) -> Option<&str> {
        Some(&self.id)
    }
    fn aliases(&self) -> &[String] {
        &self.aliases
    }
    fn path(&self) -> Option<&Path> {
        Some(&self.files.model_dir)
    }
    fn capability_group(&self) -> Option<CapabilityGroup> {
        CapabilityGroup::new(self.family.group).ok()
    }
    fn mounts_shared_extension_router(&self) -> bool {
        true
    }
    fn validate(&self) -> Result<(), HostError> {
        if !self.files.model_dir.is_dir() {
            return Err(HostError::InvalidCheckpoint {
                model: self.id.clone(),
                path: self.files.model_dir.clone(),
                reason: "Missing checkpoint directory".into(),
            });
        }
        Ok(())
    }
    fn register(
        &self,
        ctx: &mut HostRegistrationContext<'_>,
    ) -> Result<AdapterRegistration, HostError> {
        let desc = ModelDescriptor {
            id: self.id.clone(),
            family: self.family.name.into(),
            capabilities: vec![self.family.capability],
            estimated_bytes: self.bytes,
            source_path: Some(self.files.model_dir.clone()),
            default_keep_alive_s: None,
        };
        ctx.models
            .register_model(desc, Arc::new(Loader(self.clone(), ctx.backend.clone())));
        let mut reg = AdapterRegistration::default();
        reg.registered_models.push(self.id.clone());
        reg.advertised_capabilities
            .push(self.family.capability.as_str().into());
        (self.family.routes)(self, ctx, &mut reg);
        Ok(reg)
    }
}

#[cfg(any(feature = "gemma4", feature = "qwen4", feature = "cohere-asr"))]
struct Resident<T> {
    engine: T,
    bytes: u64,
    capability: ModelCapability,
}

#[cfg(any(feature = "gemma4", feature = "qwen4", feature = "cohere-asr"))]
impl<T> std::fmt::Debug for Resident<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Resident")
            .field(&self.capability)
            .field(&self.bytes)
            .finish()
    }
}

#[cfg(any(feature = "gemma4", feature = "qwen4", feature = "cohere-asr"))]
impl<T: Send + Sync + 'static> LoadedModel for Resident<T> {
    fn memory_bytes(&self) -> u64 {
        self.bytes
    }
    fn capabilities(&self) -> &[ModelCapability] {
        std::slice::from_ref(&self.capability)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

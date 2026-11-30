// We make sure this pallet uses `no_std` for compiling to Wasm.
#![cfg_attr(not(feature = "std"), no_std)]

// Re-export pallet items so that they can be accessed from the crate namespace.
pub use pallet::*;

// Bring in Vector support safely for no_std environments
extern crate alloc;

// RUNTIME ALIGNMENT: Create the SubstrateWeight structure expected by runtime/src/configs/mod.rs
pub mod weights {
	use frame_support::weights::Weight;

	pub trait WeightInfo {
		fn do_something() -> Weight { Weight::default() }
		fn cause_error() -> Weight { Weight::default() }
	}
	impl WeightInfo for () {}

	pub struct SubstrateWeight<T>(core::marker::PhantomData<T>);
	impl<T: frame_system::Config> WeightInfo for SubstrateWeight<T> {}
	impl<T> SubstrateWeight<T> {
		pub fn transmit_command() -> Weight { Weight::default() }
		pub fn register_brainwave() -> Weight { Weight::default() }
		pub fn submit_prediction() -> Weight { Weight::default() }
	}
}

// All pallet logic is defined in its own module and must be annotated by the `pallet` attribute.
#[frame_support::pallet]
pub mod pallet {
	use frame_support::{pallet_prelude::*, sp_runtime::traits::SaturatedConversion};
	use frame_system::pallet_prelude::*;
	use alloc::vec::Vec;
	use sp_core::H256;

	#[pallet::pallet]
	pub struct Pallet<T>(_);

	/// The pallet's configuration trait.
	#[pallet::config]
	pub trait Config: frame_system::Config {
		/// Uses strict Polkadot SDK event trait bindings
		type RuntimeEvent: From<Event<Self>> + IsType<<Self as frame_system::Config>::RuntimeEvent>;

		/// RUNTIME ALIGNMENT: Add the missing WeightInfo association expected by configs/mod.rs
		type WeightInfo: super::weights::WeightInfo;
	}

	/// Stores the latest cryptographic commitment (Blake2-256 hash) of operational commands per device
	#[pallet::storage]
	pub(super) type DeviceCommands<T: Config> = StorageMap<
		_,
		Blake2_128Concat,
		Vec<u8>, // Key: device_id
		H256,    // Value: Blake2-256 cryptographic commitment hash
		OptionQuery,
	>;

	/// READ BRAIN STORAGE (input): maps a device/laptop ID to its raw EEG file hash fingerprint
	#[pallet::storage]
	#[pallet::unbounded]
	pub(super) type BrainwaveRegistry<T: Config> = StorageMap<
		_,
		Blake2_128Concat,
		Vec<u8>, // Key: device_id
		Vec<u8>, // Value: SHA-256 EEG file hash fingerprint
		OptionQuery,
	>;

	/// READ BRAIN STORAGE (output): maps a device/laptop ID to its calculated ML flight command prediction
	#[pallet::storage]
	#[pallet::unbounded]
	pub(super) type BrainwavePredictions<T: Config> = StorageMap<
		_,
		Blake2_128Concat,
		Vec<u8>, // Key: device_id
		Vec<u8>, // Value: Predicted flight command string
		OptionQuery,
	>;

	/// DEVICE STATUS REGISTRY
	#[pallet::storage]
	#[pallet::unbounded]
	pub(super) type AuthorizedDevices<T: Config> = StorageMap<
		_,
		Blake2_128Concat,
		Vec<u8>, // Key: device_id
		Vec<u8>, // Value: "ACTIVE" or "REVOKED"
		OptionQuery,
	>;

	// Genesis configuration to pre-seed authorized devices
	#[pallet::genesis_config]
	#[derive(frame_support::DefaultNoBound)]
	pub struct GenesisConfig<T: Config> {
		pub _phantom: core::marker::PhantomData<T>,
	}

	#[pallet::genesis_build]
	impl<T: Config> BuildGenesisConfig for GenesisConfig<T> {
		fn build(&self) {
			// Pre-seed "drone_01" as ACTIVE automatically in the genesis block
			let initial_device = b"drone_01".to_vec();
			let active_status = b"ACTIVE".to_vec();

			<AuthorizedDevices<T>>::insert(&initial_device, &active_status);
		}
	}

	/// Events that functions in this pallet can emit.
	#[pallet::event]
	#[pallet::generate_deposit(pub(super) fn deposit_event)]
	pub enum Event<T: Config> {
		/// Emitted when an operational log commitment is anchored on-chain
		CommandIssued { device_id: Vec<u8>, command_hash: H256 },
		BrainwaveRegistered { device_id: Vec<u8>, file_hash: Vec<u8> },
		BrainwavePredicted { device_id: Vec<u8>, prediction: Vec<u8> },
		DeviceAuthorized { device_id: Vec<u8> },
		DeviceRevoked { device_id: Vec<u8> },
	}

	#[pallet::error]
	pub enum Error<T> {
		NoneValue,
		StorageOverflow,
		DeviceUnauthorized,
	}

	impl<T: Config> Pallet<T> {
		fn ensure_device_active(device_id: &[u8]) -> DispatchResult {
			let status = <AuthorizedDevices<T>>::get(device_id).unwrap_or_default();
			ensure!(status == b"ACTIVE".to_vec(), Error::<T>::DeviceUnauthorized);
			Ok(())
		}
	}

	#[pallet::call]
	impl<T: Config> Pallet<T> {
		/// Anchors a Blake2-256 cryptographic commitment of an operational telemetry/command event
		#[pallet::call_index(0)]
		#[pallet::weight(Weight::default())]
		pub fn transmit_command(
			origin: OriginFor<T>,
			device_id: Vec<u8>,
			command: Vec<u8>,
		) -> DispatchResult {
			let _sender = ensure_signed(origin)?;
			Self::ensure_device_active(&device_id)?;

			// Compute cryptographic hash commitment over (device_id, block_number, command)
			let block_num: u64 = <frame_system::Pallet<T>>::block_number().saturated_into();
			let mut preimage = Vec::new();
			preimage.extend_from_slice(&device_id);
			preimage.extend_from_slice(&block_num.to_le_bytes());
			preimage.extend_from_slice(&command);
			let command_hash = H256::from(sp_io::hashing::blake2_256(&preimage));

			// Store cryptographic commitment rather than raw command text
			<DeviceCommands<T>>::insert(&device_id, command_hash);

			// Broadcast tamper-evident commitment event
			Self::deposit_event(Event::CommandIssued { device_id, command_hash });

			Ok(())
		}

		/// Registers a new EEG file hash fingerprint for an authorized device
		#[pallet::call_index(1)]
		#[pallet::weight(Weight::default())]
		pub fn register_brainwave(
			origin: OriginFor<T>,
			device_id: Vec<u8>,
			file_hash: Vec<u8>,
		) -> DispatchResult {
			let _sender = ensure_signed(origin)?;
			Self::ensure_device_active(&device_id)?;

			<BrainwaveRegistry<T>>::insert(&device_id, &file_hash);
			Self::deposit_event(Event::BrainwaveRegistered { device_id, file_hash });

			Ok(())
		}

		/// Records an ML flight command prediction for an authorized device
		#[pallet::call_index(2)]
		#[pallet::weight(Weight::default())]
		pub fn submit_prediction(
			origin: OriginFor<T>,
			device_id: Vec<u8>,
			_file_hash: Vec<u8>,
			prediction: Vec<u8>,
		) -> DispatchResult {
			let _sender = ensure_signed(origin)?;
			Self::ensure_device_active(&device_id)?;

			<BrainwavePredictions<T>>::insert(&device_id, &prediction);
			Self::deposit_event(Event::BrainwavePredicted { device_id, prediction });

			Ok(())
		}

		/// Authorize or re-activate a Device ID (Admin / Root only)
		#[pallet::call_index(3)]
		#[pallet::weight(Weight::default())]
		pub fn authorize_device(
			origin: OriginFor<T>,
			device_id: Vec<u8>,
		) -> DispatchResult {
			ensure_root(origin)?;

			<AuthorizedDevices<T>>::insert(&device_id, b"ACTIVE".to_vec());
			Self::deposit_event(Event::DeviceAuthorized { device_id });
			Ok(())
		}

		/// Revoke a Device ID's permission to submit commands (Admin / Root only)
		#[pallet::call_index(4)]
		#[pallet::weight(Weight::default())]
		pub fn revoke_device(
			origin: OriginFor<T>,
			device_id: Vec<u8>,
		) -> DispatchResult {
			ensure_root(origin)?;

			<AuthorizedDevices<T>>::insert(&device_id, b"REVOKED".to_vec());
			Self::deposit_event(Event::DeviceRevoked { device_id });
			Ok(())
		}
	}
}

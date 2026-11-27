# source me: toolchain, caches and temp all under the output folder on /data2 (nothing on /)
O=/data2/latent-basemap-research/centroid-trainers-20261121
export RUSTUP_HOME=$O/rustup CARGO_HOME=$O/cargo CARGO_TARGET_DIR=$O/target TMPDIR=$O/tmp
export UV_CACHE_DIR=/data/cache/uv PIP_CACHE_DIR=$O/cache/pip XDG_CACHE_HOME=$O/cache
export RUSTUP_TOOLCHAIN=1.98.1 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export PATH=$O/cargo/bin:$PATH
mkdir -p $TMPDIR

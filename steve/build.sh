#!/usr/bin/env sh
# Builds tinyasr-stream, Steve's ears on tinyasr, and puts it and its two
# models where Steve looks. Needs Rust (cargo) and SDL2: on Windows an
# SDL2.dll to copy beside it (SDL2_DLL; whisper-vad's will do), elsewhere the
# system's SDL2 development package.
set -e
here=$(cd "$(dirname "$0")" && pwd)
lib="$HOME/.local/lib/tinyasr"
share="$HOME/.local/share/tinyasr"
mkdir -p "$lib" "$share"
cargo build --release --manifest-path "$here/Cargo.toml"
exe=tinyasr-stream
case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*)
	exe=tinyasr-stream.exe
	cp "${SDL2_DLL:?set SDL2_DLL to an SDL2.dll}" "$lib/"
	;;
esac
cp "$here/target/release/$exe" "$lib/"
for m in en-es-it-pt.tzf silero_vad.onnx; do
	gunzip -c "$here/../models/$m.gz" >"$share/$m"
done
echo "built $lib/$exe"

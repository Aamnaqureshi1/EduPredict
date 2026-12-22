#!/usr/bin/env bash
# Builds EduPredict.apk with the Android SDK command-line tools only (no Gradle).
# KEYSTORE defaults to a local debug-style key that is created on first use.
set -euo pipefail
cd "$(dirname "$0")"
SDK="${ANDROID_SDK_ROOT:-$(cygpath -m "$LOCALAPPDATA")/Android/Sdk}"; BT="$SDK/build-tools/36.0.0"; JAR="$SDK/platforms/android-36/android.jar"
B="${BUILD_DIR:-build}"; KEY="${KEYSTORE:-$B/edupredict.keystore}"
mkdir -p "$B"; rm -rf "$B/gen" "$B/cls" "$B/dex" "$B/assets"; mkdir -p "$B/gen" "$B/cls" "$B/dex" "$B/assets"
cp ../app/index.html "$B/assets/"
"$BT/aapt2" compile --dir res -o "$B/res.zip"
"$BT/aapt2" link -o "$B/base.apk" -I "$JAR" --manifest AndroidManifest.xml --java "$B/gen" -A "$B/assets" "$B/res.zip"
javac -nowarn --release 11 -cp "$JAR" -d "$B/cls" java/pk/edupredict/app/MainActivity.java "$B/gen/pk/edupredict/app/R.java" 2>&1 | grep -v -i "warning\|note:" || true
java -cp "$BT/lib/d8.jar" com.android.tools.r8.D8 --release --min-api 26 --lib "$JAR" --output "$B/dex" $(find "$B/cls" -name '*.class')
# jar would compress resources.arsc, which Android 11+ refuses to install, so append with Python's zipfile
python -c "import sys,zipfile; zipfile.ZipFile(sys.argv[1],'a',zipfile.ZIP_DEFLATED).write(sys.argv[2],'classes.dex')" "$B/base.apk" "$B/dex/classes.dex"
"$BT/zipalign" -f 4 "$B/base.apk" "$B/aligned.apk"
[ -f "$KEY" ] || keytool -genkeypair -keystore "$KEY" -storepass android -alias edupredict -keyalg RSA -validity 10000 -dname "CN=EduPredict" 2>/dev/null
java -jar "$BT/lib/apksigner.jar" sign --v4-signing-enabled false --ks "$KEY" --ks-pass pass:android --out ../EduPredict.apk "$B/aligned.apk"
java -jar "$BT/lib/apksigner.jar" verify --verbose ../EduPredict.apk | head -4

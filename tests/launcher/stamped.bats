#!/usr/bin/env bats
# The files researchers get: launcher/ with a release's version stamped in by
# launcher/stamp.sh, as release CI does. Up to 1.7.2 only the unstamped files
# were tested, and every released launcher took itself for a development one.

load helpers

setup() {
    STAMPED="$BATS_TEST_TMPDIR/launcher"
    cp -R "$BATS_TEST_DIRNAME/../../launcher" "$STAMPED"
    sh "$STAMPED/stamp.sh" v9.8.7
    LAUNCHER="$STAMPED/videoannotator-start"
    flow_setup
    mkdir -p "$HOME/Studies"
    saved engine=podman "image=ghcr.io/infantlab/videoannotator:latest" \
        "results=$HOME/VideoAnnotator" key=va_new_key "share=$HOME/Studies"
}

# A curl that behaves like GitHub's downloads: nothing unless redirects are followed.
fake_curl() {
    mkdir -p "$BATS_TEST_TMPDIR/fake"
    cat > "$BATS_TEST_TMPDIR/fake/curl" <<'CURL'
#!/bin/sh
follow=0 out=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out=$2; shift ;;
        --max-time) shift ;;
        --*) ;;
        -*L*) follow=1 ;;
        http*) echo "$1" >> "$CURL_LOG" ;;
    esac
    shift
done
[ $follow = 1 ] || exit 0
if [ -n "$out" ]; then echo downloaded > "$out"; else echo downloaded; fi
CURL
    chmod +x "$BATS_TEST_TMPDIR/fake/curl"
    export CURL_LOG="$BATS_TEST_TMPDIR/curl.log"
    PATH="$BATS_TEST_TMPDIR/fake:$PATH"
}

@test "stamping leaves no placeholder and keeps the launcher executable" {
    ! grep -rl '@VERSION@' "$STAMPED"/videoannotator-start* "$STAMPED"/install.*
    [ -x "$LAUNCHER" ]
}

@test "a released launcher runs its own version, not as a development launcher" {
    run main
    [ "$status" -eq 0 ]
    [[ "$output" != *"development launcher"* ]]
    grep '^run ' "$ENGINE_LOG" | grep -q 'ghcr.io/infantlab/videoannotator:9.8.7'
}

@test "a released launcher updates itself when there is a newer release" {
    va_latest_release() { echo v9.9.0; }
    va_install_release() { echo "$1" > "$STATE/installed"; }
    mkdir -p "$HOME/.local/bin"
    printf '#!/bin/sh\necho "new launcher: $*"\n' > "$HOME/.local/bin/videoannotator-start"
    chmod +x "$HOME/.local/bin/videoannotator-start"
    run main update
    [ "$status" -eq 0 ]
    [ "$(cat "$STATE/installed")" = v9.9.0 ]
    [[ "$output" == *"new launcher: update --continue"* ]]
}

@test "downloads follow GitHub's redirects" {
    # The real va_http: flow_setup replaced it with the pretend server's.
    VA_SOURCE_ONLY=1 . "$LAUNCHER"
    fake_curl
    [ "$(va_http https://github.com/x/install.sh)" = downloaded ]
}

@test "an empty download is a failed update, not a finished one" {
    va_http() { :; }
    run va_install_release v9.9.0
    [ "$status" -ne 0 ]
}

@test "the stamped installer fetches its own release; a checkout's, the latest" {
    fake_curl
    sh "$STAMPED/install.sh" --no-shortcut --quiet
    grep -qx 'https://github.com/InfantLab/VideoAnnotator/releases/download/v9.8.7/videoannotator-start' "$CURL_LOG"
    sh "$BATS_TEST_DIRNAME/../../launcher/install.sh" --no-shortcut --quiet
    grep -qx 'https://github.com/InfantLab/VideoAnnotator/releases/latest/download/videoannotator-start' "$CURL_LOG"
}

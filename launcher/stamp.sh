#!/bin/sh
# Puts a release's version into the launcher and its installers, in DIR:
#   launcher/stamp.sh 1.7.3 [DIR]
# Release CI runs it before attaching them to the release; the tests run it too,
# because the stamped files are what researchers get.
set -eu
version=${1#v}
dir=${2:-$(dirname "$0")}
for file in videoannotator-start videoannotator-start.ps1 install.sh install.ps1; do
    sed "s/@VERSION@/$version/g" "$dir/$file" > "$dir/$file.stamped"
    # Not mv: that would lose the executable bit.
    cat "$dir/$file.stamped" > "$dir/$file"
    rm -f "$dir/$file.stamped"
    if grep -q '@VERSION@' "$dir/$file"; then
        echo "$file still has the placeholder" >&2
        exit 1
    fi
done

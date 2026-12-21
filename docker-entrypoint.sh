#!/bin/sh
set -e
umask "${UMASK:-002}"

# Started with `user:` in Compose: nothing to switch.
[ "$(id -u)" = 0 ] || exec "$@"

PUID="${PUID:-1000}"
PGID="${PGID:-1000}"
mkdir -p /data /models
chown -R "$PUID:$PGID" /data
# Files that are already on the NAS keep their owner. Only an empty folder, which Docker may have
# just created as root, is handed over.
[ -n "$(ls -A /models)" ] || chown "$PUID:$PGID" /models 2>/dev/null || true
exec setpriv --reuid "$PUID" --regid "$PGID" --clear-groups "$@"

#!/usr/bin/env python3
"""Local port-forward 127.0.0.1:LOCAL_PORT -> remote 127.0.0.1:8000.

Used to expose the GR00T HTTP inference service running on the GPU host to
the local Stonefish client without opening a public port.

    REMOTE_HOST=... REMOTE_PORT=... REMOTE_USER=... REMOTE_PASS=... \
        python3 tools/vln/ssh_tunnel.py

Requires paramiko (installed system-wide on this machine).
"""
import os
import select
import socket
import sys
import threading
import time

import paramiko

HOST = os.environ['REMOTE_HOST']
PORT = int(os.environ.get('REMOTE_PORT', '22'))
USER = os.environ['REMOTE_USER']
PASS = os.environ['REMOTE_PASS']
LOCAL_PORT = int(os.environ.get('LOCAL_PORT', '18000'))
REMOTE_HOST = os.environ.get('REMOTE_TARGET_HOST', '127.0.0.1')
REMOTE_PORT = int(os.environ.get('REMOTE_TARGET_PORT', '8000'))


def pump(a, b):
    try:
        while True:
            r, _, _ = select.select([a, b], [], [], 1.0)
            if a in r:
                data = a.recv(65536)
                if not data:
                    break
                b.sendall(data)
            if b in r:
                data = b.recv(65536)
                if not data:
                    break
                a.sendall(data)
    except Exception:
        pass
    finally:
        try:
            a.close()
        except Exception:
            pass
        try:
            b.close()
        except Exception:
            pass


def handle(transport, conn):
    try:
        chan = transport.open_channel(
            'direct-tcpip', (REMOTE_HOST, REMOTE_PORT), conn.getpeername())
    except Exception as exc:
        print(f'open_channel failed: {exc}', flush=True)
        conn.close()
        return
    threading.Thread(target=pump, args=(conn, chan), daemon=True).start()


def main():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS,
                   timeout=30, banner_timeout=30, auth_timeout=30)
    transport = client.get_transport()
    transport.set_keepalive(30)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(('127.0.0.1', LOCAL_PORT))
    server.listen(16)
    print(f'tunnel 127.0.0.1:{LOCAL_PORT} -> '
          f'{HOST}:{PORT} -> {REMOTE_HOST}:{REMOTE_PORT}', flush=True)
    try:
        while True:
            conn, _ = server.accept()
            handle(transport, conn)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        client.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())

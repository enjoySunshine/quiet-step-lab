#!/bin/sh
python3 -c "
try:
    from tinygrad.runtime.support.system import APLRemotePCIDevice
    APLRemotePCIDevice.ensure_app()
except Exception as e:
    print(e)
    exit(1)
"

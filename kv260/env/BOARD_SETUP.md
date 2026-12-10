# Board setup that the board scripts assume

`sw/board/deploy.py` and `sw/board/deploy_v3.py` bring an already set-up KV260 to a measurable state after a reboot or a new bitstream. This file lists that set-up. Everything here was done over SSH from the development laptop with `sw/board/remote.py` (paramiko, `env/requirements.txt`); the sudo password is read from the `KRIA_PW` environment variable and stored nowhere.

## Board and operating system

| | |
|---|---|
| Board | AMD Kria KV260 Vision AI Starter Kit (K26 SOM; `ZynqMP KV260 revB`), 4 x Cortex-A53, 4 GB |
| Image | Kria Ubuntu 22.04 for the KV260; `/etc/os-release`: Ubuntu 22.04.5 LTS, aarch64. The release name of the SD-card image file was not recorded. |
| Kernel | `5.15.0-1062-xilinx-zynqmp` at first contact (2026-11-25). Ubuntu's automatic security updates installed `5.15.0-1080-xilinx-zynqmp`, running from 2026-11-29. Every headline board number (2.32 ms, r = 0.827, 0.61 ms) was measured on 5.15.0-1080. |
| Stock tools used | `xmutil` and `dfx-mgr` (load / unload the app), `fpgautil` (reconfiguration timing only), the `ina260_u14` hwmon device for power (`sw/board/measure_power*.py`), gcc / g++ 11.4.0, make, python3 3.10.12, git. PYNQ is not installed and not needed. |

## u-dma-buf (contiguous buffer for the kernel's input and output)

- Source: release v5.6.2 of `github.com/ikwzm/udmabuf` (BSD-2-Clause), kept on the board in `~/sagru/udmabuf`.
- Build, for the running kernel: `make KERNEL_SRC=/lib/modules/$(uname -r)/build all`. The Makefile's own `all` target sets `CONFIG_U_DMA_BUF=m`; a plain kbuild call builds nothing.
- Load: `sudo insmod ./u-dma-buf.ko udmabuf0=1048576`: one 1 MB buffer, `/dev/udmabuf0`; its physical address is in `/sys/class/u-dma-buf/udmabuf0/phys_addr` (0x37f00000 on this board).
- It is not loaded at boot. `deploy.py` rebuilds it when the kernel version changed and loads it after every reboot.
- The host programs set `sync_mode` 2 (write-combining) themselves. The default `O_SYNC` mode maps the buffer as device memory, where `memcpy` faults with SIGBUS.

## App folder and overlay

- `/lib/firmware/xilinx/sagru/` holds `sagru.bit.bin`, `sagru.dtbo` and `shell.json`, from `hw/builds/<build>/` (the measured bitstreams, their md5 and how the overlays are compiled are in `hw/builds/README.md`).
- Load: `sudo xmutil unloadapp; sudo xmutil loadapp sagru`. The overlay sets PL clock 0 to 250 MHz (`/sys/kernel/debug/clk/clk_summary`: `pl0_ref` 249,999,998 Hz). The kernel's control registers are at 0xA0000000 (64 KB), reached through `/dev/mem`.
- Always `xmutil unloadapp` before `systemctl stop dfx-mgr`. Otherwise the overlay stays applied, later loads fail silently while `xmutil` prints "loaded", and the old bitstream keeps running; check the frame counter or, for v3, the UIO device.
- v3 bitstreams: the overlay adds a generic-uio node for the completion interrupt; the host needs `sudo modprobe uio_pdrv_genirq of_id=generic-uio` (not persistent; `deploy_v3.py` does it) and finds the device by its name `sagru-irq` in `/sys/class/uio/*/name`.

## Host programs and golden vectors

- `~/sagru/host/` holds the host programs and a `golden/` folder with the golden vectors of every tag used, copied flat from `ref/golden/txt_<tag>/` (`<tag>_x.txt`, `<tag>_y.txt`, `<tag>_bank.txt`, ...).
- `sagru_host` (the original host program, used with kernels v1 and v2; verify / bench / stream): `g++ -O2 -std=c++17 -o sagru_host sagru_host.cpp -lpthread` (`deploy.py` builds it).
- `sagru_host2` (the optimized host data path; the 0.61 ms result): `g++ -O3 -std=c++17 -o sagru_host2 sagru_host2.cpp -lpthread`.
- Timing runs pin the host to core 3 at real-time priority: `sudo taskset -c 3 chrt -f 50 ./sagru_host2 ...`. Linux throttles a real-time thread that never sleeps for 50 ms per second (`sched_rt_runtime_us` 950,000); the paced runs and `sagru_host2`'s sleep-then-poll wait avoid it.
- Board scripts take the board's host name and user from `env/board.yaml` (`access`; SSH key login as `ubuntu`).

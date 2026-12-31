# 7. Jetson Nano Network Configuration

## 7.1 Network Configuration Overview {#network-overview}

The original Nano carrier provides Ethernet. For Wi-Fi, use an adapter or module supported by your specific carrier and Jetson Linux release. Find the address on the Nano before connecting from a laptop.

```bash
ip -br addr
hostname
```

| Setup | Use it for |
| --- | --- |
| Nano and laptop on the same LAN | SSH, file transfers, and reading the local guide from another device |
| Direct Ethernet between the two devices | A bench connection when a router is unavailable |
| Nano desktop | Initial setup and camera previews with a monitor |
| Local static site | Reading the guide on a laptop or the Nano, even with robot electronics off |

The stock MasterPi image provisions its own network and app discovery services. This edition uses the Nano's standard Linux networking for setup and control.

## 7.2 Direct Connection Mode {#direct-connection}

1. Connect the Nano and laptop with Ethernet.
2. If there is no DHCP server, assign the two Ethernet interfaces addresses on a dedicated subnet. For example, use `192.168.52.2/24` on the Nano and `192.168.52.1/24` on the laptop if that subnet is unused on both systems. Set no default gateway on this dedicated link.
3. On the Nano, check `ip -br addr` and confirm the Ethernet address.
4. Connect to the Nano with SSH using its actual first-boot username.

```bash
ssh YOUR_USER@192.168.52.2
```

If the Nano is not reachable, check link state, the assigned addresses, and `systemctl status ssh` locally. Restore the normal interface settings when you move the Nano back to the regular LAN.

## 7.3 Connect in LAN Mode {#lan-mode}

Connect both devices to the same router using Ethernet or a supported Wi-Fi adapter. Use the Nano desktop or its installed network tools to join your Wi-Fi. Check that the LAN permits the devices to reach each other.

```bash
# On the Nano
ip -br addr

# On the laptop, using the address shown above
ssh YOUR_USER@JETSON_IP
```

### 7.3.1 Host this wiki on the Nano

The ZIP includes a ready-built `site/` directory. From the extracted folder on the laptop, copy it to a new directory on the Nano.

```bash
ssh YOUR_USER@JETSON_IP 'mkdir -p ~/masterpi-wiki'
scp -r site YOUR_USER@JETSON_IP:~/masterpi-wiki/
```

In an SSH session on the Nano, run the following and replace `JETSON_IP` with the Nano's numeric LAN address.

```bash
cd ~/masterpi-wiki/site
python3 -m http.server 8080 --bind JETSON_IP
```

On the laptop, open `http://JETSON_IP:8080`. To read it only on the hosting machine, use `--bind 127.0.0.1` and open `http://127.0.0.1:8080`. Search and navigation work from the built files. Use `Ctrl+C` in the server terminal when you are finished.

### Sources

- [Hiwonder MasterPi stock network modes](https://wiki.hiwonder.com/projects/MasterPi/en/latest/docs/11_network_configuration.html)
- [NVIDIA Jetson Nano first-boot and networking setup](https://developer.nvidia.com/embedded/learn/get-started-jetson-nano-devkit)
- [Python local HTTP server options](https://docs.python.org/3/library/http.server.html)

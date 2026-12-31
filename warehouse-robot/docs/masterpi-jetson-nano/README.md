# MasterPi on Jetson Nano

An offline documentation site for adapting the MasterPi robot to the original NVIDIA Jetson Nano 4GB. It follows the chapter sequence of the Hiwonder wiki and includes original Jetson instructions, diagrams, and bench examples.

## Serve the site

The built site is not in the repository, so build it once (see [Edit and rebuild](#edit-and-rebuild)). Then run the following from this folder.

```bash
cd site
python3 -m http.server 8080 --bind 127.0.0.1
```

Open **http://127.0.0.1:8080** on the same machine. For example, to serve from the Nano to a laptop on your own LAN, copy `site/` to the Nano, run the command there with the Nano's LAN IP in place of `127.0.0.1`, and open `http://JETSON_IP:8080` from the laptop. Serve `site/` as the root of its own HTTP origin.

The site works offline once served. Links to vendor references and downloads use the internet. The Python server is for local use.

## Edit and rebuild

With Node.js 22 or newer on a development computer, run these from this folder.

```bash
npm ci
npm run docs:build
```

The build writes `site/`. Run `npm run dev` for live reload while editing. Chapters are Markdown files in `docs/projects/MasterPi/en/latest/docs/`. Diagrams and downloadable examples are in `docs/public/`.

## Hardware scope

The guide targets NVIDIA's original Nano 4GB developer kit and the Model A expansion board documented for the MasterPi Pi 5 kit. The expansion board revision, pinout, firmware, and motion limits require confirmation on the actual unit. Example scripts use the Hiwonder SDK obtained separately from the official source linked in the Appendix. The site's browser interface serves documentation. Run hardware examples explicitly from the Nano terminal.

[Reference wiki](https://wiki.hiwonder.com/projects/MasterPi/en/latest/docs/1.getting_ready.html)

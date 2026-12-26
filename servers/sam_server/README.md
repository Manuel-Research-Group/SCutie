# SAM click server

This is a click-segmentation and mask-propagation server for SAM-family models, used by the GUI's **Model AI** menu. The GUI clients are `gui/sam_click_controller.py` (clicks) and `gui/sam_propagator.py` (propagation).

The server runs in its own conda env, `sam3` (Python 3.12, torch 2.10 + cu128). The GUI env stays at Python 3.10. The two talk over HTTP on `127.0.0.1`.

## Run

Do these steps once:

```bash
conda env create -f servers/sam_server/environment.yml
git clone https://github.com/facebookresearch/sam3 ~/forks/sam3 && conda run -n sam3 pip install -e ~/forks/sam3
conda run -n sam3 hf auth login          # access to facebook/sam3 must be granted first
```

Then start a server:

```bash
make sam-server MODEL=sam3                                              # SAM 3 (HF facebook/sam3, sam3.pt)
make sam-server MODEL=sam2.1 CKPT=gui/sam2/checkpoints/sam2.1_hiera_large.pt   # SAM 2.1 baseline
make sam-server MODEL=fake                                              # no GPU, disk masks; for GUI testing
make sam-server-test
```

In the GUI you can choose the model directly: **Model AI → RITM / SAM 3 / SAM 2.1**.

- **Starting:** when no matching server is running, SCutie starts one in the `sam3` env. RITM stays active until the server reports ready, which takes about 20 s for SAM 3. The menu entry shows "starting…" meanwhile.
- **Switching:** choosing SAM 2.1 while SCutie's SAM 3 server is running restarts that server with the other model.
- **Stopping:** use **Model AI → Stop SAM server**. The server is also stopped when the GUI closes.
- **A server SCutie did not start:** if one already answers on the port, it is used only if it serves the chosen model. It is never killed.
- **Settings:** **Model AI → SAM server settings…** (also under Environment settings) sets the conda env, port, auto-start and weights. The defaults come from `sam_server:` in `cutie/config/gui_config.yaml`.
- **Log:** the server log is written to `$TMPDIR/scutie_sam_server.log`.

**SAM 3.1 is not a click model.** The `facebook/sam3.1` repo only ships the video multiplex checkpoint, `sam3.1_multiplex.pt`. The image ("SAM 1 task") model is `sam3.pt`. SAM 3.1 could become another propagator; it is not supported yet.

## API

| Endpoint | Body | Reply |
|---|---|---|
| `GET /info` | – | `name`, `impl`, `weights_path`, `weights_sha256`, `config`, `device`, `propagation` (recorded by the event log as a `model_activated` event) |
| `POST /images` | multipart `file` (lossless PNG) | `{image_id, height, width}` |
| `POST /predict` | `{image_id, clicks: [[x, y, label]], box: [x1, y1, x2, y2] \| null}` | `{height, width, score, mask_png}` |

`mask_png` is an 8-bit probability map (base64 PNG) at the original resolution. A `404` from `/predict` means the image was evicted from the server's GPU cache. Upload it again; the client does this automatically.

## Semantics

These follow SAM's own interactive protocol.

- **Full prompt on every request.** The client always sends the whole prompt, meaning the box plus every click so far. The server replays it:
  - The first click uses multimask output when there is no box, and the candidate with the best predicted IoU is kept.
  - Each later click adds all clicks so far, plus the previous step's low-res logits as `mask_input`.
- **Results depend only on the prompt.** A result is a pure function of (image, box, clicks, prior). Every prefix is cached, so a new click costs one decoder pass, and undo costs none.
- **YOLO boxes persist.** A YOLO box stays a prompt for every later click on the same object and frame. It is forgotten when the object changes.
- **Existing masks are edited, not replaced.** When the object already has a mask (from propagation, a previous session or the brush), the client sends it as `prior_png` and SAM starts from it (`mask_input`). The client then applies only the connected change under the click: a positive click never removes pixels, a negative click never adds any. To start over, reset the object on that frame first.

## Propagation with SAM 3

**Model AI → Propagation → SAM 3 (server)** replaces Cutie with the video tracker inside `sam3.pt`. The same server and weights handle clicks and propagation. SAM 2.1 is click-only here.

- Reference frames work like Cutie's permanent memory: the frame where a propagation starts, plus every committed frame. Each run uses the 8 nearest. Changing the propagator empties the memory.
- An object missing from a reference frame is treated as unknown there, not as absent, so an object annotated later is not erased near older references. SAM still decides on its own when an object leaves the scene.
- An object missing from the frame where a run starts stays out until the run reaches a reference that has it. To stop an object, erase it on a frame and propagate from that frame.
- Frames are streamed one by one, so video length does not affect memory use.
- Output is a hard label map, so saved soft masks contain only 0 or 255.
- Cutie's memory settings and gauges do not apply.
- As with Cutie, propagating an object again replaces its masks, but never takes pixels saved for another object. To compare propagators, use one workspace for each.
- Measured on an RTX 3060 at 1080p: 0.5 s per frame with 3 objects and 0.8 s with 8 (Cutie: 0.06 to 0.09 s).

| Endpoint | Body | Answer |
|---|---|---|
| `POST /propagation/start` | npz `frames, images, masks, n_frames, reverse` | `{}` |
| `POST /propagation/step` | npz `frame, image`, consecutive frames | label map PNG |
| `POST /propagation/stop` | none | `{}` |

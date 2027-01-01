# ModelVault

A model hub for your NAS. Browse Hugging Face, pick a quant, and the files land in a normal folder that every computer on your network can read. It handles GGUF for llama.cpp, Ollama and LM Studio, and safetensors for vLLM and ComfyUI.

⭐ **If ModelVault is useful to you, please [leave a star on GitHub](https://github.com/Tech-Flicks/ModelVault).** It helps other people find it.

[![GitHub stars](https://img.shields.io/github/stars/Tech-Flicks/ModelVault?style=social)](https://github.com/Tech-Flicks/ModelVault/stargazers)

![The Model Hub, with trending GGUF models from Hugging Face](docs/screenshots/store.png)

| Model page | Leaderboard (sample data) |
| --- | --- |
| ![A model's description from Hugging Face](docs/screenshots/model.png) | ![The leaderboard with invented models and scores](docs/screenshots/leaderboard.png) |

| Library | Downloads |
| --- | --- |
| ![The library, with the models on the NAS](docs/screenshots/library.png) | ![A download at 238 MB/s, above the finished ones](docs/screenshots/downloads.png) |

- **Model Hub**: search and filter GGUF or safetensors models with logos, descriptions, downloads, likes and licenses, straight from Hugging Face.
- **Paste anything**: a Hugging Face page, a file link, or an `ollama run hf.co/…` line opens the model with that quant selected.
- **Intelligence scores** (optional): with a free Artificial Analysis key, models show their score and rank, and the Model Hub can sort by it.
- **Leaderboard**: a ranked chart of the scored models. Choose which ones it shows, and open the ones you can download.
- **Quant picker**: enter your GPU and RAM once and see which quants fit, with a recommended one selected. Set the context length with a slider: the memory it takes is worked out from each model's own shape.
- **Complete models**: every part of a split model, including a table that several quants share, plus the image projector a vision model needs.
- **Safetensors**: whole models for vLLM and Transformers with their configuration and tokenizer, Diffusers pipelines by precision, and single files for ComfyUI. See [below](#safetensors).
- **Fast, careful downloads**: Hugging Face's Xet protocol with a parallel HTTPS fallback. Pause, resume, survive restarts, limit the speed. Each file is checked against its published SHA-256 before it appears in your folder.
- **Overnight downloads**: use **Start later** to queue big models for a set time, or move a running download to tonight. The time is the one on your own clock, whatever time zone the container uses. If the server is off at that moment, the download starts when it is back.
- **Alerts** (optional): a message on Discord, ntfy or Unraid when a download finishes or fails, or when a model you own has a newer version.
- **Share links**: send someone a download link with an optional password and expiry date. They need no account.
- **Library**: also shows models you copied in yourself. Check files for damage, find models that were updated, and copy the command to run them in llama.cpp, Ollama, LM Studio or vLLM, or the paths for ComfyUI.
- **Ready to run** (optional): new downloads show up by themselves in llama-swap or in llama.cpp's multi-model server, and deleted models disappear from them.
- **Storage cleanup**: see which models take the most space and delete several at once. It shows what you really get back, because quants can share a file.
- **API keys**: let scripts and AI agents search for models and queue downloads.
- **Accounts**: admins and members.

## Start

```sh
git clone https://github.com/Tech-Flicks/ModelVault && cd ModelVault
cp .env.example .env      # set MODELS_PATH, PUID and PGID
docker compose up -d
```

This pulls the ready-made image for Intel, AMD and ARM machines. To build it yourself, use `docker compose up -d --build`. NAS apps that only take a Compose file work too: paste [compose.yaml](compose.yaml), remove the `build: .` line and fill in the paths.

Open `http://<nas>:8080` and create the admin account. Do this right away: until then, anyone who can reach the page can create it. You can also set `ADMIN_USERNAME` and `ADMIN_PASSWORD` before the first start.

To update:

```sh
docker compose pull && docker compose up -d
```

### Unraid

Open the Unraid terminal and paste this. It adds a ready-filled form, and leaves an existing ModelVault form alone:

```sh
F=/boot/config/plugins/dockerMan/templates-user/my-ModelVault.xml
[ -e "$F" ] && echo "You already have a ModelVault form" || curl -fsSL -o "$F" https://raw.githubusercontent.com/Tech-Flicks/ModelVault/main/templates/modelvault.xml
```

1. Go to **Docker > Add Container** and choose **ModelVault** under **Template**.
2. Check the port (`8029`) and the models share (`/mnt/user/models`). The tokens and other optional settings are under **Show more settings**.
3. Click **Apply**, then open the WebUI from the container's icon and create the admin account right away.

If you added the container by hand, you don't need the form. Edit the container and set `PUID` to `99` and `PGID` to `100`, Unraid's own file owner. Models downloaded under another owner keep it, so hand them over once with `chown -R 99:100 /mnt/user/models`. If the icon is missing, switch to **Advanced View** and paste this into **Icon URL**:

```
https://raw.githubusercontent.com/Tech-Flicks/ModelVault/main/frontend/public/icon.png
```

## Where the files go

```
MODELS_PATH/
  unsloth/Qwen3.8-27B-GGUF/
    Qwen3.8-27B-UD-Q4_K_M.gguf
    mmproj-F16.gguf
```

Real files, no links or caches, so SMB, NFS and other containers can use them directly. LM Studio expects this same layout. Some models have one large table that every quant needs as its second part. It is downloaded once, and each quant gets a hard link to it under the name llama.cpp looks for. A hard link looks like an ordinary file to every program and takes no extra space. If the volume does not support hard links, each quant gets its own copy.

### Safetensors

Choose **Safetensors** as the format in the Model Hub, or paste a link. The choice is remembered in your browser.

- **Complete models** are everything vLLM or Transformers needs, in one folder: `vllm serve /path/to/models/Qwen/Qwen3-8B`. The same weights in other formats (`original/`, `.bin`, `.pth`, ONNX) are left out. Where Mistral publishes its own format too, you can pick either. Some models come with Python files, which only run if you tell vLLM or Transformers to trust them.
- **Pipelines** for Diffusers are offered in each precision they are published in. Two precisions share their small files on disk.
- **Single files** are for ComfyUI, and you can pick just the ones your workflow asks for. They keep the repository's folders. **How to run** in the library writes the `extra_model_paths.yaml` entry that makes ComfyUI find all of them, so nothing has to be moved or copied.

The small text files have no SHA-256 on Hugging Face, so they are checked against their Git hash. A fixed chat template or configuration therefore also counts as a newer version.

Unfinished downloads stay in the hidden `.modelvault` folder on the same volume.

**On the NAS itself:** set `MODELS_PATH` to the shared folder, for example `/volume1/models` on Synology. Set `PUID` and `PGID` to the user that owns it (run `id` over SSH). New files are group writable (`UMASK=002`).

**On another machine:** mount the NAS share on the Docker host and point `MODELS_PATH` at the mount, or let Docker mount it:

```yaml
volumes:
  models:
    driver_opts:
      type: nfs
      o: addr=192.168.1.10,rw,nfsvers=4
      device: ":/volume1/models"
```

Then use `models:/models` in the service. Keep `DATA_PATH` on a local disk, because SQLite is not reliable on network shares.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `MODELS_PATH` | `./models` | Folder for the models |
| `DATA_PATH` | `./data` | Accounts, settings and the queue |
| `VERSION` | `latest` | Image version to run |
| `PORT` | `8080` | |
| `PUID`, `PGID`, `UMASK` | `1000`, `1000`, `002` | Owner and permissions of new files |
| `HF_TOKEN` | | Hugging Face token. Can be set in the app instead |
| `AA_API_KEY` | | Artificial Analysis key for scores. Can be set in the app instead |
| `PUBLIC_URL` | | Address to use in share links. Default is the address you have open |
| `ADMIN_USERNAME`, `ADMIN_PASSWORD` | | Create the first admin without the setup page |

A token is optional. It raises rate limits and gives access to gated models whose terms you accepted. It is stored in `DATA_PATH` and never sent to the browser.

### Intelligence scores

Create a free key at [Artificial Analysis](https://artificialanalysis.ai/data-api) and save it under **Settings > Intelligence scores**. ModelVault then fetches their list once a day. Without a key, nothing is requested and the Model Hub looks the same as before.

Scores belong to the original model, not to a particular quant. Their list has no Hugging Face names, so ModelVault matches maker and model name exactly and shows nothing when it is not sure. Fine-tunes and modified versions get no score. The free plan is for internal use with credit, so scores are only shown to signed-in people and never on share pages.

The **Leaderboard** page ranks the whole list. Each person chooses which models their chart shows, and the choice is saved with their account. It can also be limited to models that fit the GPU and RAM entered under **Settings > Your machine**. A model counts as fitting when a quant of at least 4 bits does, because smaller ones can fall far short of the score, and when it can read the context length chosen at the top of the page. To know which models can be downloaded, ModelVault looks each one up on Hugging Face. This starts the first time someone opens the page, takes several minutes for the full list, and is kept: found models are looked up again after a week, the others after a day.

### What fits

Every model page and the leaderboard compare the memory a model needs with the GPU and RAM entered under **Settings > Your machine**. The estimate has three parts:

- the files that are loaded, including the image projector
- the context, for the length you chose with the slider
- room to work in: 8% of the files, and at least 0.5 GB

The memory for the context depends on the model's shape, so ModelVault reads it from the start of the GGUF file, without downloading the rest. It follows the rules of llama.cpp for its server's defaults, which are a 16-bit cache and four requests at once that share the context. A server set to one request or a smaller cache type needs less. When the file cannot be read, for example because you have not accepted the model's terms, the page says that the number is a guess.

### Alerts

An admin sets these up under **Settings > Alerts**. ModelVault sends a test message first and saves the channel only when that works.

- **Discord**: create a webhook in the channel's settings and paste its address.
- **ntfy**: enter the topic's address, on ntfy.sh or your own server, and an access token if the topic is protected.
- **Unraid** 7.2 or newer: enter the server's address and an API key from **Settings > Management Access > API Keys** that may create notifications. If the container has its own IP address, turn on **Host access to custom networks** in Unraid's Docker settings, or it cannot reach the server.

Paused and cancelled downloads send nothing. If a service cannot be reached, ModelVault tries again for about two and a half hours, unless it is restarted. With `PUBLIC_URL` set, Discord and ntfy messages link to the right page.

ModelVault looks for newer versions once a day. You can change this to once a week or switch it off. Each new version is announced once, and the library shows an **Update** button next to the model. Nothing is downloaded by itself.

### API keys

Everyone can create keys for their own scripts and AI agents under **Settings > API keys**. A key is either search only, or can also queue, pause, resume, reschedule and cancel downloads. No key can delete models, create share links, or open accounts and settings. Admins see everyone's keys and can delete them. Changing a password does not stop that person's keys, so delete a key you no longer trust.

Send the key with every request. This finds a model, lists its quants, downloads one and follows it:

```sh
URL=http://<nas>:8080
AUTH="Authorization: Bearer mv_…"

curl -H "$AUTH" "$URL/api/hub/search?q=qwen&sort=downloads"
curl -H "$AUTH" "$URL/api/hub/models/unsloth/Qwen3.8-27B-GGUF"     # each quant has a "key" under "variants"
curl -H "$AUTH" "$URL/api/downloads" --json '{"repo": "unsloth/Qwen3.8-27B-GGUF", "variants": ["Qwen3.8-27B-UD-Q4_K_M.gguf"]}'
curl -H "$AUTH" "$URL/api/downloads/12"                            # the id comes from the line above
```

`GET /api/openapi.json` describes every request a key can make, in the OpenAPI format that many agent tools can import. Fetch it with the key too. Keys travel as readable text over plain HTTP, so use HTTPS outside your own network.

If you have memory to spare, add `HF_XET_HIGH_PERFORMANCE: "1"` to the service's environment to let Xet use more of the connection.

ModelVault keeps Xet's download buffer at about 1 GB for one download and 1.5 GB in total. If downloads are slower than your connection and disk allow, raise `HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE` (`1gb`) and `HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT` (`1500mb`) the same way.

### Model servers

ModelVault can keep a list of your models for [llama-swap](https://github.com/mostlygeek/llama-swap) and for [llama.cpp's server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#using-multiple-models), so you never write a command or config entry for a new download. An admin turns this on under **Settings > Model servers**, then connects the program once. It needs the same models folder mounted. If it sees that folder under another path than `/models`, enter that path.

| | llama-swap (230 or newer) | llama.cpp server |
| --- | --- | --- |
| Setting | `-config-dir /models/modelvault-config` with `-watch-config`, or `LLAMA_SWAP_CONFIG_DIR` in its unified images | `LLAMA_ARG_MODELS_PRESET=/models/modelvault-config/llama-cpp.ini`, or `--models-preset`. Remove any setting that loads one fixed model |
| New models appear | Within seconds | At once if you enter the server's address in ModelVault, otherwise after a restart |
| The running model | Is unloaded when the list changes | Carries on |
| Your own config | Keeps working next to it. A model name may only be used once | Options on the server's own command apply to every model |

Turn it on in ModelVault first, because both programs expect the folder or file to exist when they start. Vision models get their image projector, and embedding and reranking models get the option they need. Each model is listed under its file name, and keeps that name. **How to run** in the library shows it.

The unified llama-swap images drop their default config file when `LLAMA_SWAP_CONFIG_DIR` is set. If you have your own, set `LLAMA_SWAP_CONFIG` to its path as well.

llama-swap gives a model two minutes to load. For big models on slow disks, raise `healthCheckTimeout` in your own llama-swap config.

Models you copy in yourself are added within about 5 minutes. Incomplete, unreadable and image generation models are left out. Don't edit the files in `modelvault-config`, because they are overwritten.

## Sharing outside your network

Put ModelVault behind a reverse proxy with HTTPS and set `PUBLIC_URL` to its address. Set `FORWARDED_ALLOW_IPS` to the proxy's IP so logins are marked secure and rate limits see the real visitor. Switch off response buffering in the proxy, since the files are large.

## Feedback

[Report a problem or suggest an idea](https://github.com/Tech-Flicks/ModelVault/issues/new/choose). The app links there too, from the side menu and the bottom of Settings.

## Releasing

In GitHub, open **Actions > Release > Run workflow** and choose patch, minor or major. The workflow runs every test on `main`, publishes `ghcr.io/tech-flicks/modelvault` for amd64 and arm64 with the tags `1.2.3`, `1.2` and `latest`, then creates the `v1.2.3` tag and a GitHub release with generated notes. The first release is 0.1.0.

GitHub keeps a new package private at first. After the first release, open the package's settings and change its visibility to public once, or nobody can pull it without signing in.

## Development

```sh
cd backend && pip install -r requirements-dev.txt && pytest       # local stand-in for Hugging Face
python -m tests.live_check                                        # the real one, downloads about 80 MB
MODELS_DIR=/tmp/models DATA_DIR=/tmp/data uvicorn app.main:app --port 8080
cd frontend && npm install && npm run dev
```

## License

[MIT](LICENSE)

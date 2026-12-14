# <img src="img/go.png" alt="PoKéDeX" width="50"/> Pokédex: AI assistant to a world of dreams and adventures
<img width="350" align="right" alt="pokedex" src="img/pokedex.png" />

The goal of this application is to provide an AI assistant to the world of Pokémon.

It consists in a stack of services orchestrated by Kubernetes. In a nutshell, it encompasses an UI and an inference service. A middleware intercepts the requests between these services, processes them, and augments them with information from a vector DB. The answer is then streamed back to the user.

The project is designed to run on a gaming computer with a Nvidia GPU. It is compatible with GNU/Linux and Windows WSL. It has been succesfully run on 12Go VRAM + 128Go RAM. It may run with more limited resources with lighter models.

Only the game European languages (🇬🇧, 🇪🇸, 🇫🇷, 🇩🇪, 🇮🇹) are currently supported.

All Pokémon data come from [PokeAPI](https://github.com/PokeAPI/pokeapi).

## 📱 Utilization

Interact with the assistant directly from the web UI. The assistant is designed to cover 3 use cases:

- Find Pokémon given a description.
- Find the description of a given Pokémon.
- Cross information and address complex requests.

Each claim of the answer is checked against the Pokémon documents before being written.

<details><summary>🔎 Example</summary>

<img width="830" height="698" alt="image" src="https://github.com/user-attachments/assets/2a9c3312-0c25-4d6d-96dd-1c32b0bdcdfb" />

</details>

## 🛠️ Technical documentation

<details><summary>🏗️ Architecture</summary>

<img width="800" alt="architecture" src="https://github.com/user-attachments/assets/ee3df836-879f-49ce-baf5-706a88de180c" />

The project is built as a stack of microservices orchestrated by [k3s](https://github.com/k3s-io/k3s), a light distribution of kubernetes. The services are:

- [Ollama](https://github.com/ollama/ollama), the inference provider. It has access to the GPU and runs the generation LLM.
- [Qdrant](https://github.com/qdrant/qdrant), the vector database. It contains all the information about the Pokémon.
- [Open-WebUI](https://github.com/open-webui/open-webui), the user interface. It organizes the conversations as familiar AI interfaces.
- [Jupyter notebook](https://github.com/jupyter/notebook), which is needed to fill the vector database, and that may also be used for development purposes.
- [Nginx-ingress](https://github.com/kubernetes/ingress-nginx) and [Cert-manager](https://github.com/cert-manager/cert-manager), which respectively route and encrypt the traffic between the user and the server.
- The [custom agent](/agent/agent/Agent.py), represented by Ditto. It mimics Ollama's API, so that Open-WebUI is plugged to it as if it were Ollama.
- ["Swissknife"](/swissknife/swissknife/app.py), represented by Rotom. It has access to the GPU and runs a small LLM with Hugging Face `transformers`. It exposes 3 primitives:
  - `embed`: the embedding of a text is the internal representation of the network at its last token, read from an intermediate layer (by default the 3rd from the last).
  - `logit`: the difference between the log-probabilities of the tokens `Yes` and `No`, as the next token after a closed question. It is used for reranking (`rerank`), for the double-check of the regex hits (`check_regex`) and for the claim verification (`check_claims`).
  - `typed_gen`: a greedy generation constrained to a flat JSON object of `Literal`, `bool` and `int` fields. The JSON schema is turned into a regex, and at each step the most likely token that keeps the text a valid prefix of the regex is picked. It is used for the gate.

Most services need a volume, indicated by a cylinder on the graph. The jupyter notebook and the agent volumes are mapped to `pokedex/notebook/` and `pokedex/logs/` respectively, so that their content can easily be accessed. The agent writes a trace of each request in `pokedex/logs/`.

If a fixed IP address is available, the project can be readily exposed to the Internet. If not, a VPS tunnel may be envisaged.
</details>
</br>

<details><summary>🎢 Pipeline</summary>
  
At each request, the agent:

1. **Gate**: detects the language and checks that the request is about Pokémon, with a JSON-constrained generation by the swissknife. Otherwise, it politely declines.
2. **Mentions**: finds the Pokémon names with a fuzzy regex, double-checked by the swissknife, and fetches their documents (🔎).
3. **Research**: the LLM loops over its tools: vector search (📚), lookup by name (📖) and progress notes to the user. New documents are reranked by the swissknife.
4. **Claims**: the LLM submits claims citing their documents. Each claim is verified by the swissknife; if any is rejected, the LLM must fix them and resubmit. The accepted claims are then reranked, and only the relevant ones are kept (🪶).
5. **Answer**: the relevant claims are written into the final answer, in a clean context, streamed back to the user.

The progress of steps 2 to 4 is shown in the thinking panel of the UI.
</details>
</br>

<details><summary>🦙 Models</summary>

The inference is realised by 2 models:

- [Qwen4-35B-A3B](https://ollama.com/library/qwen4), the generation LLM served by Ollama (`qwen4:35b-a3b-q4_K_M`). It drives the research with tools, writes the claims and the final answer. As a mixture of experts with only 3B active parameters, it remains fast while partly offloaded to the RAM. Its hybrid attention (Gated DeltaNet linear layers + gated attention) keeps long agentic contexts cheap. It can be changed in `agent/agent/config.yaml`.
- [Ministral-3-3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16), run by the swissknife and quantized at load time (int8 by default). It is small enough to sit next to the generation LLM on the GPU, and multilingual across the supported languages. As a pure attention transformer, its hidden states make clean embeddings and the KV cache of a shared prefix (the conversation) is reused across the yes/no judgments. A single model provides the embeddings, all the yes/no judgments (regex double-check, reranking, claim verification) and the gate. It can be changed at the top of `swissknife/swissknife/model.py`.
</details>

## 🚀 Launch the project

Start by cloning the repo:

```sh
git clone https://github.com/almarch/pokedex.git
cd pokedex
```

</br>
<details><summary>🐋 Nvidia container toolkit installation</summary>

The [Nvidia container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) is needed.

```sh
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
&& curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
sed "s/\$(ARCH)/$(dpkg --print-architecture)/g" | \
sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update
sudo apt install -y nvidia-container-toolkit
```
</details>
</br>

<details><summary>🛞 Set-up Kubernetes</summary>

```sh
# install brew
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
echo 'eval "$(/home/linuxbrew/.linuxbrew/bin/brew shellenv)"' >> ~/.bashrc
eval "$(/home/linuxbrew/.linuxbrew/bin/brew shellenv)"

brew install kubectl k9s helm

# install & start k3s
curl -sfL https://get.k3s.io | \
  K3S_KUBECONFIG_MODE=644 \
  INSTALL_K3S_EXEC="--disable traefik" \
  sh -

sudo systemctl stop k3s
sudo systemctl start k3s
```

<!-- Desinstall & reinstall it all:
```sh
sudo /usr/local/bin/k3s-uninstall.sh
sudo rm -rf /var/lib/rancher /var/lib/kubelet
```-->

To load kubectl, k9s & helm:

```sh
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
```

Install ingress and cert-manager:

```sh
helm repo add ingress-nginx https://kubernetes.github.io/ingress-nginx
helm repo add jetstack https://charts.jetstack.io
helm repo update

helm install ingress-nginx ingress-nginx/ingress-nginx \
  --namespace ingress-nginx \
  --create-namespace \
  --set controller.kind=DaemonSet \
  --set controller.hostNetwork=true \
  --set controller.hostPort.enabled=true \
  --set controller.dnsPolicy=ClusterFirstWithHostNet \
  --set controller.service.type=ClusterIP

helm install cert-manager jetstack/cert-manager \
  --namespace cert-manager \
  --create-namespace \
  --set crds.enabled=true
```

Then set-up the nvidia plugin:

```sh
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.5/nvidia-device-plugin.yml

kubectl patch daemonset -n kube-system nvidia-device-plugin-daemonset \
  --type merge \
  -p '{"spec":{"template":{"spec":{"runtimeClassName":"nvidia"}}}}'

kubectl rollout restart daemonset/nvidia-device-plugin-daemonset -n kube-system

kubectl describe node | grep -i nvidia
```
</details>
</br>

<details><summary>🪟 WSL specificities</summary>

In `C:/Users/myUser`, create: `.wslconfig` with:

```conf
[wsl2]
kernelCommandLine = cgroup_no_v1=all systemd.unified_cgroup_hierarchy=1
```

Then, from the WSL, in `/etc/wsl.conf`:

```conf
[boot]
systemd=true
command="/etc/startup.sh"
```

And in `/etc/startup.sh`:

```sh
#!/bin/bash
mount --make-rshared /

if [ ! -e /dev/nvidia0 ]; then
    mkdir -p /dev/nvidia-uvm
    mknod -m 666 /dev/nvidia0 c 195 0
    mknod -m 666 /dev/nvidiactl c 195 255
    mknod -m 666 /dev/nvidia-modeset c 195 254
    mknod -m 666 /dev/nvidia-uvm c 510 0
    mknod -m 666 /dev/nvidia-uvm-tools c 510 1
fi
```

Make it executable:

```sh
sudo chmod +x /etc/startup.sh
```

Restart the WSL. From PowerShell:

```sh
wsl --shutdown
bash
sudo systemctl restart k3s
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
```
</details>
</br>

<details><summary>🗺️ App deployment</summary>

To interact with Kubernetes:

```sh
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
```

Generate all secrets:

```sh
echo "WEBUI_SECRET_KEY=$(cat /dev/urandom | tr -dc 'A-Za-z0-9' | fold -w 32 | head -n 1)" > .env

kubectl create secret generic all-secrets \
  --from-env-file=.env \
  --dry-run=client -o yaml > k8s/secrets.yaml

kubectl apply -f k8s/secrets.yaml
```

Mount the log & notebook volumes (this step may have to be run at each reboot of the server):

```sh
sudo mkdir -p /mnt/k3s/logs
sudo mkdir -p /mnt/k3s/notebook
sudo mount --bind "$(pwd)/logs" /mnt/k3s/logs
sudo mount --bind "$(pwd)/notebook" /mnt/k3s/notebook
```

Build the custom images and provide them to k3s:

```sh
docker build -t poke-agent:latest -f dockerfiles/dockerfile.agent .
docker build -t poke-notebook:latest -f dockerfiles/dockerfile.notebook .
docker build -t poke-swissknife:latest -f dockerfiles/dockerfile.swissknife .

docker save poke-agent:latest | sudo k3s ctr images import -
docker save poke-notebook:latest | sudo k3s ctr images import -
docker save poke-swissknife:latest | sudo k3s ctr images import -
```

K3s use docker latest images automatically.
Load and deploy all services:

```sh
kubectl apply -R -f k8s/
```

Check the installation status:

```sh
k9s
```

All models are automatically pulled at start, which may take some time the first time.

The web UI is now available at https://localhost.
- Make the LLM accessible to all users.
- Set up accounts to the family & friends you would like to share the app with.

</details>
</br>

<details><summary>🧩 Fill the Vector DB</summary>
The vector DB must be filled using the jupyter-notebook service, accessible at https://localhost:8888/lab/workspaces/auto-n/tree/pokemons.ipynb.

To access the notebook, forward the port to localhost:

```sh
kubectl port-forward svc/notebook 8888:8888
```

</details>
</br>

<details><summary>🕳️ Tunneling</summary>

<img src="https://github.com/user-attachments/assets/86197798-9039-484b-9874-85f529fba932" width="100px" align="right"/>

In the absence of an available fixed IP, it is possible access the application through a VPS tunnel.

In other terms, we want some services from the GPU server, let's call it A, to be accessible from anywhere, including from machine C. In the middle, B is the VPS used as a tunnel. 

Name|A  |B  |C  |
---|---|---|---
Description|GPU server  |VPS  |Client  |
Role|Host the services  |Host the tunnel  |Use the Pokédex  | 
User|userA  |root  | doesn't matter   | 
IP|doesn't matter  |11.22.33.44  | doesn't matter  | 

The services we need are:
- The web UI, available at ports 80/443. This port will be exposed on the web.
- The notebook, available at port 8888. This port will remain available for private use only.
- A SSH endpoint. Port 22 of the gaming machine (A) will be exposed through port 2222 of the VPS (B).

### From A) the gaming machine

The VPS must allow gateway ports. In `/etc/ssh/sshd_config`:

```config
AllowTcpForwarding yes
GatewayPorts yes
PermitRootLogin yes
```

Then:

```sh
sudo systemctl restart ssh
```

To access ports 80 and 443, the VPS user must be root. If no root user exists, from the VPS:

```sh
sudo passwd root
```

The ports are then pushed to the VPS from the GPU server:

```sh
screen

sudo ssh -N -R 80:localhost:80 -R 443:localhost:443 -R 8888:localhost:8888 -R 2222:localhost:22 root@11.22.33.44
```

### From B) the VPS

The VPS firewall has to be parameterized:

```sh
sudo ufw allow 2222
sudo ufw allow 443
sudo ufw allow 80
sudo ufw reload
```

The UI is now available world-wide at https://11.22.33.44, using self-signed certificates.

### From C) the client

The jupyter notebook is pulled from the VPS:

```sh
ssh -N -L 8888:localhost:8888 root@11.22.33.44
```

The notebook is now available for the client at https://localhost:8888.

And the VPS is a direct tunnel to the gaming machine A:

```sh
ssh -p 2222 userA@11.22.33.44
```

</details>

## ⚠️ Disclaimer

The information provided by this Pokédex is for informational purposes only and does not replace professional advice from certified Pokémon experts. Pokémon can be unpredictable and potentially dangerous. Avoid walking in tall grass without proper precautions. If your Pokémon requires specific care, training, or medical attention, please consult the nearest Pokémon Center.


## ⚖️ License

This work is licensed under GPL-3.0.

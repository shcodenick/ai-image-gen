## Installation

If you add some non-public models create account on HuggingFace and a token with repository accesses and run:

```bash
pip install huggingface_hub
hf auth login
```

Standard setup:

```bash
sudo apt update && sudo apt install -y python3-pip python3-venv git
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

**First run in a given style will download the model! (couple of GB)**

Basic, using different styles (models):

```bash
python generate.py --style flux      --prompt "a neon samurai in the rain"
python generate.py --style realistic --prompt "portrait of an astronaut on Mars"
python generate.py --style artistic  --prompt "enchanted forest with glowing mushrooms"
python generate.py --style hq        --prompt "aerial view of a coastal town at golden hour"
```

Full control over all parameters:

```bash
python generate.py \
  --style realistic \
  --prompt "a red fox in a snowy pine forest, golden hour" \
  --output fox.png \
  --steps 40 \
  --scale 8.0 \
  --width 768 \
  --height 768 \
  --seed 42
  ```
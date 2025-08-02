#bash start.sh

git clone https://taaha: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@github.com/taaha/inside-diffusion-models.git

cd inside-diffusion-models

pip install uv

uv sync

huggingface-cli login --token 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

git config --global user.email "taaha.s.bajwa@gmail.com"
git config --global user.name "taaha"

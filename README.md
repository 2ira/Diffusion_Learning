# Diffusion_Learning

## DDPM
### task 1: Forward: add noise to a graph

### task 2: Unet to learn forward and backward process

env error: ERROR: Failed building wheel for pyarrow
sudo apt update
sudo apt install -y -V ca-certificates lsb-release wget
wget https://apache.jfrog.io/artifactory/arrow/$(lsb_release --id --short | tr 'A-Z' 'a-z')/apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb
sudo dpkg -i apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb
sudo apt update
sudo apt install -y python3-pyarrow # can't use it
pip install pyarrow --only-binary pyarrow

sudo apt update && sudo apt install -y \
    libarrow-dev libarrow-python-dev \
    cmake build-essential pkg-config
sudo apt --fix-broken install -y


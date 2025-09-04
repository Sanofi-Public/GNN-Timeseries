

conda create --prefix /home/envs/temporalgnn python==3.12 -y

# Activate the newly created conda environment
source activate /home/envs/temporalgnn || conda activate /home/envs/temporalgnn

# Check if the conda environment is activated
if [ "$CONDA_DEFAULT_ENV" != "temporalgnn" ]; then
    echo "Failed to activate the temporalgnn conda environment. Exiting."
    exit 1
fi

pip install -q torch==2.5.1
pip install -q pandas==1.3.5
pip install -q numpy==1.26.4
pip install -q torch-scatter~=2.1.0 torch-sparse~=0.6.16 torch-cluster~=1.6.0 torch-spline-conv~=1.2.1 torch-geometric==2.2.0 -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
pip install -q torch-geometric-temporal==0.54.0
pip install -q scikit-learn==1.6.0



conda install ipykernel -y
python -m ipykernel install --user --name temporalgnn --display-name "Python ([temporalgnn])"

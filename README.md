## SPAN-Hi package

This package is under active development. The current primary goal is to develop a background profile description based on the foreground populations. You can clone
the Github package using the following command line syntax

```
git clone https://github.com/srijaniiserprinceton/span-hi.git
```

## Installing the python environment
If you are unsure about having the correct Python environment, or are a new Python user, I would recommend setting up an enviroment using the two lines below. Note that
the default name of the environment will be `pyspedas` but you can change this to anything you want (such as `myenv`) by changing the name in the first line of `pyspedas_env.yml`.
```
conda env create --file pyspedas_env.yml
conda activate pyspedas
```

## How to run the code

Make sure the data is in the directory listed as `PSP_DATA_DIR` in your shell environment. You can check this using 

```
echo $PSP_DATA_DIR
```

If you do not have it setup, you can just do (or add the following line to your ~/.bashrc file so it is done automatically everytime)

```
export PSP_DATA_DIR='<absolute_path_to_your_psp_data_dir>'
```

Then, choose the date (and time index range) you want to look at in the file `fit_gaussians_from_blobs.py` under `if __name__=='__main__'` 
and simply execute the Python script as follows

```
python fit_gaussians_from_blobs.py
```

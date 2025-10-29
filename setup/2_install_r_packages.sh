# rBayesianOptimization - https://cran.r-project.org/web/packages/rBayesianOptimization/index.html
# gbm - https://cran.r-project.org/web/packages/gbm/index.html
# xgboost - https://cran.r-project.org/web/packages/xgboost/index.html
# catboost - https://catboost.ai/docs/en/installation/r-installation-binary-installation
#          - catboost-R-Linux-1.2.8.tgz

# copy everything from GCS folder to local tmp folder
mkdir -p /tmp/r_binaries
gsutil cp gs://r_binaries/* /tmp/r_binaries/

# install all libraries from local tmp folder

install.packages('remotes')
remotes::install_version("rBayesianOptimization", version = "1.2.1")
install.packages("/tmp/r_binaries/gbm_2.2.2.tar", repos=NULL, type="source")
remotes::install_url('https://github.com/catboost/catboost/releases/download/v1.2.8/catboost-R-linux-aarch64-1.2.8.tgz', INSTALL_opts = c("--no-multiarch", "--no-test-load"))
remotes::install_version("xgboost", version = "1.7.11.1")
# for classification
install.packages("pROC")


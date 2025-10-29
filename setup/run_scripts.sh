# run at background
nohup Rscript scripts/reg_condo/bayes_with_cv_guidegb.R > condo.log 2>/dev/null &

# list jobs
jobs -l

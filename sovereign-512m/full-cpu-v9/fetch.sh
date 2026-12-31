set -e
getfile(){ curl --retry 2 --max-time 360 -LfsS "$2" -o "$1.tmp" && mv "$1.tmp" "$1"; }
getfile oasst.gz https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/2023-04-12_oasst_all.messages.jsonl.gz &
getfile finqa.json https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json &
getfile python.rst https://raw.githubusercontent.com/python/cpython/3.12/Doc/tutorial/datastructures.rst &
getfile python2.rst https://raw.githubusercontent.com/python/cpython/3.12/Doc/tutorial/errors.rst &
for pair in en:41 es:13 fr:17 pt:06;do lang=${pair%:*}; getfile "$lang.parquet" "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.$lang/train-00000-of-000${pair#*:}.parquet" & done
wait

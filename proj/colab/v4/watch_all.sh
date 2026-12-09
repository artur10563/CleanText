#!/bin/bash
# Стежить за всіма ноутбуками на Kaggle; завершується, коли хоч один змінив стан на COMPLETE/ERROR/CANCEL (виводить назву).
cd "$(dirname "$0")/../.."
while true; do
  for n in dev confirm_main confirm_detect control256; do
    s=$(PYTHONUTF8=1 py colab/v4/kaggle_run.py status nikgusachenko $n 2>&1 | tail -1)
    echo "$(date +%H:%M) $n $s" >> colab/v4/_watch.log
    case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) echo "$n: $s"; exit 0;; esac
  done
  sleep 600
done

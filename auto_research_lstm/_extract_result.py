import re, json, sys
run = sys.argv[1]
log = open(f'{run}/output/starembed-lstm-research.log', encoding='utf-8').read()
i = log.index('RESULT_JSON ')
frag = log[i + len('RESULT_JSON '):]
end = frag.index('\\n"}')
raw = frag[:end]
# data is a JSON string literal: unescape \" and \\
raw = raw.replace('\\"', '"').replace('\\\\', '\\')
obj = json.loads(raw)
json.dump(obj, open(f'{run}/result.json', 'w'), indent=2)
v, t = obj['metrics_val'], obj['metrics_test']
print('wrote', f'{run}/result.json')
for k in v:
    print(f"{k:20s} val={v[k]:.4f} test={t[k]:.4f}")
print('epochs', obj['epochs_completed'], 'train_s', round(obj['train_seconds'], 1), obj['stopped_reason'])

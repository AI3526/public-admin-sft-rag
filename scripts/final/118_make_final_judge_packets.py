# 최종 61문항 판정용 묶음 만들기: 기본/SFT 답을 섞어 A/B로 가리고 4묶음으로 나눈다.
import json, random, sys
OUT = sys.argv[1]
L = lambda f: json.load(open(f, encoding='utf-8'))
locked = {i['final_no']: i for i in L('data/locked/final_v3_locked.json')['items']}
inputs = {json.loads(l)['row_id']: json.loads(l) for l in open('colab/upload/final_v3_inputs.jsonl', encoding='utf-8')}
base = {r['row_id']: r for r in L('data/results/final/colab_out/base_final.json')['results']}
sft = {r['row_id']: r for r in L('data/results/final/colab_out/sft_final.json')['results']}
rng = random.Random(20261210)
ids = sorted(inputs); packet = []; mapping = {}
for rid in ids:
    it = locked[rid]; flip = rng.random() < 0.5
    A, B = (sft[rid], base[rid]) if flip else (base[rid], sft[rid])
    mapping[rid] = {'A': 'sft' if flip else 'base', 'B': 'base' if flip else 'sft'}
    ev = [{'doc': e['doc'], 'page': e['page'], 'quote': e['quote']} for e in it['evidence']]
    packet.append({'id': rid, 'kind': it['kind'], 'edge_type': it.get('edge_type'), 'expected_action': it.get('expected_action'),
        'question': it['question'], 'reference_answer': it['answer'], 'expected': it.get('expected'),
        'must': it['keyfacts'].get('must'), 'critical(참고)': it['keyfacts'].get('critical'), 'pitfalls(참고)': it['keyfacts'].get('pitfalls'),
        'evidence': ev, 'model_input_context': inputs[rid]['context'],
        'answers': {'A': A['answer'], 'B': B['answer']}})
sizes = [16, 15, 15, 15]; k = 0
for n, s in enumerate(sizes, 1):
    json.dump(packet[k:k + s], open(f'{OUT}/final_packet_{n}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); k += s
json.dump(mapping, open(f'{OUT}/final_mapping_SECRET.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(len(packet), sum(1 for m in mapping.values() if m['A'] == 'sft'))

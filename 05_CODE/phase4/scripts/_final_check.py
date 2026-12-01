import json
print("=== ПРОВЕРКА ВСЕХ ЧИСЕЛ ИЗ ОТЧЁТОВ ===")
print()
# 1. Gate 1 table
rows={}
for line in open('raw_data/a2_partial.jsonl'):
    r=json.loads(line); rows[r['variant']+'|'+str(r.get('sigma'))+'|'+str(r.get('bits'))]=r
b20=19.319852919607456; b5=17.0244
print("Gate 1, 20 окон (baseline 19.3199):")
for k,r in rows.items():
    if r.get('n_windows')==20 and r['variant']!='fp32':
        print(f"  {r['variant']:22s} PPL={r['ppl']:8.3f} ratio={r['ppl_ratio']:.3f}  computed={r['ppl']/b20:.3f}")
print()
print("Gate 1, 5 окон (baseline 17.0244):")
for k,r in sorted(rows.items(), key=lambda x:str(x[1].get('sigma') or x[1].get('bits'))):
    if r.get('n_windows')==5 and r['variant'].startswith('noise'):
        print(f"  {r['variant']:18s} sigma={str(r.get('sigma')):5s} ratio={r['ppl_ratio']:.3f} sqnr={r.get('sqnr_db') or 0:5.1f}")
print()
print("DAC:")
for k,r in sorted(rows.items(), key=lambda x:-(x[1].get('bits') or 0)):
    if r['variant']=='dac_quantised':
        print(f"  {r['bits']:2d} bit: ratio={r['ppl_ratio']:10.1f} sqnr={r.get('sqnr_db')}")
print()
# 2. consistency: 2-window INT4 from my run
print("Мой прогон (6 окон): 17.116 -> 30.104 = %.3f" % (30.104/17.116))

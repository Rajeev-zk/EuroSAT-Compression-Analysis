from analysis_rules import frontier, cliff
import subprocess,sys

subprocess.run([sys.executable,'weight_codec.py'],check=True)
a,b,c,d = [dict(bytes=x,acc=y) for x,y in [(100,.95),(75,.94),(60,.89),(80,.93)]]
assert frontier([a,b,c,d]) == [c,b,a]
assert cliff([a,b,c]) == (b,c)
assert cliff([a,b]) is None
assert frontier([dict(bytes=75,acc=.93),b])==[b]
print('Frontier and cliff checks passed')

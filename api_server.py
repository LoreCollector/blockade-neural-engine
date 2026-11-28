from __future__ import annotations
import json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from blockade_game import State, PawnAction, WallAction
from blockade_neural_mcts import NeuralMCTSAgent
from blockade_network import make_blockade_evaluator

ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT/'best.pt'
SIMULATIONS=int(os.environ.get('BLOCKADE_SIMULATIONS','160'))
MAX_CHILDREN=int(os.environ.get('BLOCKADE_MAX_CHILDREN','24'))
EVALUATOR=make_blockade_evaluator(CHECKPOINT)

def from_payload(d):
    p=d['p']; walls=d['walls']; depth=int(d.get('depth',0)); w=h=9
    height=8; size=w*height; hw=bytearray(size); vw=bytearray(size); ha=set(); va=set()
    for raw in d.get('h',[]):
        x,y=map(int,raw.split(',')); ha.add((x,y)); hw[y*w+x]=1; hw[y*w+x+1]=1
    for raw in d.get('v',[]):
        x,y=map(int,raw.split(',')); va.add((x,y)); vw[y*w+x]=1; vw[(y+1)*w+x]=1
    return State(width=9,height=8,depth=depth,player1pos=tuple(p[0]),player2pos=tuple(p[1]),walls_p1=int(walls[0]),walls_p2=int(walls[1]),hwalls=hw,vwalls=vw,hwall_anchors=ha,vwall_anchors=va)

def action_json(a,s):
    if isinstance(a,PawnAction):
        x,y=s._pawn_destination(a);return {'t':'p','d':list(a.direction),'to':[x,y]}
    return {'t':'w','x':a.x,'y':a.y,'o':a.orientation}

def describe(a,s):
    if isinstance(a,PawnAction):
        x,y=s._pawn_destination(a);return f'Move to row {8-y}, column {x+1}'
    if a.orientation=='h':
        row=8-a.y
        return f'Place a horizontal wall above squares (row {row}, column {a.x+1}) and (row {row}, column {a.x+2})'
    row=7-a.y; col=a.x+2
    return f'Place a vertical wall to the left of squares (row {row}, column {col}) and (row {row+1}, column {col})'

class Handler(BaseHTTPRequestHandler):
    def send_json(self,code,obj):
        data=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Access-Control-Allow-Origin','*');self.send_header('Access-Control-Allow-Headers','Content-Type');self.send_header('Access-Control-Allow-Methods','POST, OPTIONS');self.end_headers();self.wfile.write(data)
    def do_OPTIONS(self): self.send_json(200,{'ok':True})
    def do_GET(self): self.send_json(200,{'ok':True,'engine':'Blockade neural MCTS','simulations':SIMULATIONS})
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length','0')); payload=json.loads(self.rfile.read(n)); state=from_payload(payload['state'])
            requested_simulations=int(payload.get('simulations',SIMULATIONS))
            simulations=max(1,min(256,requested_simulations))
            agent=NeuralMCTSAgent(EVALUATOR,simulations=simulations,max_children=MAX_CHILDREN)
            legal=state.get_legal_actions()
            if not legal: return self.send_json(400,{'error':'No legal actions'})
            # One MCTS search supplies both the selected move and its analysis.
            selected_action=agent.choose_action(state); ranked=agent.last_analysis
            # Root value is already available from that search; avoid a second
            # neural-network inference just to calculate the evaluation bar.
            root_value=agent.last_root_value
            blue_value=float(root_value) if state.is_player1_turn() else -float(root_value)
            moves=[]
            for row in ranked[:5]:
                a=row['action']; q=float(row['q'])
                moves.append({'action':action_json(a,state),'description':describe(a,state),'q':q,'visits':int(row['visits']),'prior':float(row['prior']),'path_delta':int(row.get('path_delta',0)),'defense_bonus':float(row.get('defense_bonus',0.0))})
            policy=[]
            for row in agent.last_policy[:20]:
                a=row['action']
                policy.append({'action':action_json(a,state),'description':describe(a,state),'prior':float(row['prior'])})
            if self.path=='/move':
                selected_row=next((row for row in ranked if row['action']==selected_action),None)
                q=float(selected_row['q']) if selected_row else 0.0
                if selected_row is None:
                    selected_prior=next((float(row['prior']) for row in agent.last_policy if row['action']==selected_action),0.0)
                    moves.insert(0,{'action':action_json(selected_action,state),'description':describe(selected_action,state),'q':q,'visits':0,'prior':selected_prior,'path_delta':0,'defense_bonus':0.0})
                return self.send_json(200,{'action':action_json(selected_action,state),'description':describe(selected_action,state),'q':q,'blue_value':blue_value,'simulations':simulations,'moves':moves,'policy':policy,'engine':'Neural MCTS'})
            return self.send_json(200,{'engine':'Neural MCTS','moves':moves,'policy':policy,'blue_value':blue_value,'simulations':simulations})
        except Exception as e: return self.send_json(500,{'error':str(e)})
    def log_message(self,*args): pass

if __name__=='__main__':
    port=int(os.environ.get('PORT','8000'));print(f'Blockade neural engine listening on :{port}');ThreadingHTTPServer(('0.0.0.0',port),Handler).serve_forever()

"""
Deep Learning Neural Network — NumPy from scratch
Vectorised forward/backward, Adam/SGD, full state for visualization
"""
import numpy as np

# ── Activations ────────────────────────────────────────────────

def _gelu(x):
    return 0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))

def _dgelu(x):
    t = np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3))
    return 0.5*(1+t)+0.5*x*(1-t**2)*np.sqrt(2/np.pi)*(1+3*0.044715*x**2)

_ACTS = {
    'relu':      (lambda x: np.maximum(0,x),                          lambda x,_: (x>0).astype(float)),
    'leakyrelu': (lambda x: np.where(x>0,x,0.1*x),                   lambda x,_: np.where(x>0,1.0,0.1)),
    'sigmoid':   (lambda x: 1/(1+np.exp(-np.clip(x,-500,500))),
                  lambda x,a: a*(1-a)),
    'tanh':      (lambda x: np.tanh(x),                               lambda x,a: 1-a**2),
    'gelu':      (_gelu,                                              lambda x,_: _dgelu(x)),
    'swish':     (lambda x: x/(1+np.exp(-x)),
                  lambda x,a: a+1/(1+np.exp(-x))*(1-a)),
    'elu':       (lambda x: np.where(x>=0,x,np.exp(x)-1),
                  lambda x,_: np.where(x>=0,1.0,np.exp(x))),
    'linear':    (lambda x: x,                                        lambda x,_: np.ones_like(x)),
}

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

# ── Layer ──────────────────────────────────────────────────────

class Layer:
    def __init__(self, n_in, n_out, act='relu'):
        self.n_in  = n_in
        self.n_out = n_out
        self.act   = act
        # He init for relu-family, Xavier otherwise
        s = np.sqrt(2.0/n_in) if act in ('relu','leakyrelu','gelu','swish','elu') \
            else np.sqrt(1.0/n_in)
        self.W  = np.random.randn(n_in, n_out) * s
        self.b  = np.zeros(n_out)
        # Adam moments
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self._cache = {}

    def forward(self, x):                     # x: (B, n_in)
        z = x @ self.W + self.b              # (B, n_out)
        a = _ACTS[self.act][0](z)
        self._cache = dict(x=x, z=z, a=a)
        return a

    def backward(self, da):                   # da: (B, n_out)
        c  = self._cache
        dz = da * _ACTS[self.act][1](c['z'], c['a'])
        self._cache['dW'] = c['x'].T @ dz    # (n_in, n_out)
        self._cache['db'] = dz.sum(0)        # (n_out,)
        return dz @ self.W.T                  # (B, n_in)

    def adam_step(self, t, lr=1e-3, wd=0, b1=0.9, b2=0.999, eps=1e-8):
        dW = self._cache['dW'] + wd*self.W
        db = self._cache['db']
        self.mW = b1*self.mW + (1-b1)*dW;   self.vW = b2*self.vW + (1-b2)*dW**2
        self.mb = b1*self.mb + (1-b1)*db;   self.vb = b2*self.vb + (1-b2)*db**2
        mhW = self.mW/(1-b1**t);  vhW = self.vW/(1-b2**t)
        mhb = self.mb/(1-b1**t);  vhb = self.vb/(1-b2**t)
        self.W -= lr * mhW / (np.sqrt(vhW)+eps)
        self.b -= lr * mhb / (np.sqrt(vhb)+eps)

    def sgd_step(self, lr, momentum=0.9):
        dW, db = self._cache['dW'], self._cache['db']
        self.mW = momentum*self.mW + (1-momentum)*dW
        self.mb = momentum*self.mb + (1-momentum)*db
        self.W -= lr*self.mW;  self.b -= lr*self.mb

    def grad_norm(self):
        return float(np.linalg.norm(self._cache.get('dW', 0)))

    def weight_norm(self):
        return float(np.linalg.norm(self.W))

    def weight_stats(self):
        w = self.W.flatten()
        return dict(mn=float(w.min()), mx=float(w.max()),
                    mean=float(w.mean()), std=float(w.std()),
                    W=self.W.tolist(), b=self.b.tolist())

# ── Deep Network ───────────────────────────────────────────────

class DLNN:
    def __init__(self, layer_defs):
        self.layers = [Layer(**d) for d in layer_defs]
        self.step_t = 0

    def forward_all(self, X):
        """Returns list of activations: a[0]=input, a[i]=after layer i-1"""
        acts = [X]
        for l in self.layers:
            acts.append(l.forward(acts[-1]))
        return acts

    def predict(self, X):
        a = X
        for l in self.layers: a = l.forward(a)
        return a

    def predict_classes(self, X):
        out = self.predict(X)
        if out.shape[1] == 1: return (out[:,0]>=0.5).astype(int)
        return softmax(out).argmax(axis=1)

    def predict_proba_max(self, X):
        out = self.predict(X)
        if out.shape[1] == 1: return np.clip(out[:,0],0,1)
        return softmax(out).max(axis=1)

    def train_batch(self, Xb, Yb, lr, optimizer='adam', loss='cce', wd=0):
        self.step_t += 1
        acts = self.forward_all(Xb)
        out  = acts[-1]
        n    = len(Yb)

        if loss == 'cce':
            probs = softmax(out)
            L     = -np.mean(np.log(probs[np.arange(n), Yb]+1e-7))
            acc   = np.mean(probs.argmax(1)==Yb)
            dL    = probs.copy(); dL[np.arange(n), Yb] -= 1; dL /= n
        elif loss == 'bce':
            p     = np.clip(out[:,0], 1e-7, 1-1e-7)
            L     = -np.mean(Yb*np.log(p)+(1-Yb)*np.log(1-p))
            acc   = np.mean((p>=0.5)==Yb)
            dL    = ((p - Yb)/n).reshape(-1,1)
        else:  # mse
            L     = np.mean((out[:,0]-Yb)**2)
            acc   = 0.0
            dL    = (2*(out[:,0]-Yb)/n).reshape(-1,1)

        g = dL
        for l in reversed(self.layers): g = l.backward(g)
        for l in self.layers:
            if optimizer == 'adam': l.adam_step(self.step_t, lr, wd)
            else:                   l.sgd_step(lr)

        return float(L), float(acc)

    def evaluate(self, X, Y, loss='cce'):
        out = self.predict(X); n = len(Y)
        if loss == 'cce':
            p   = softmax(out)
            L   = -np.mean(np.log(p[np.arange(n),Y]+1e-7))
            acc = np.mean(p.argmax(1)==Y)
        elif loss == 'bce':
            p   = np.clip(out[:,0],1e-7,1-1e-7)
            L   = -np.mean(Y*np.log(p)+(1-Y)*np.log(1-p))
            acc = np.mean((p>=0.5)==Y)
        else:
            L = np.mean((out[:,0]-Y)**2); acc = 0.0
        return float(L), float(acc)

    def count_params(self):
        return sum(l.W.size+l.b.size for l in self.layers)

    def get_state_for_sample(self, x):
        """Full per-neuron state for one sample — used by network diagram"""
        acts = self.forward_all(np.array([x]))
        return [a[0].tolist() for a in acts]  # list of lists

    def get_all_weights(self):
        return [l.weight_stats() for l in self.layers]

    def get_grad_norms(self):
        return [l.grad_norm() for l in self.layers]

    def get_weight_norms(self):
        return [l.weight_norm() for l in self.layers]

    def decision_boundary(self, res=55, xlim=(-1.5,1.5), ylim=(-1.5,1.5)):
        xs = np.linspace(*xlim, res)
        ys = np.linspace(*ylim, res)
        grid = np.array([[x,y] for y in ys for x in xs])
        cls  = self.predict_classes(grid).tolist()
        prob = self.predict_proba_max(grid).tolist()
        return dict(classes=cls, prob=prob, res=res)

    def save(self, path):
        import json
        with open(path,'w',encoding='utf-8') as f:
            json.dump({'layers':[dict(n_in=l.n_in,n_out=l.n_out,act=l.act,
                       W=l.W.tolist(),b=l.b.tolist()) for l in self.layers],
                       'step_t':self.step_t}, f)

    @classmethod
    def load(cls, path):
        import json
        with open(path,encoding='utf-8') as f: d=json.load(f)
        m = cls([dict(n_in=l['n_in'],n_out=l['n_out'],act=l['act']) for l in d['layers']])
        for i,l in enumerate(d['layers']):
            m.layers[i].W = np.array(l['W']); m.layers[i].b = np.array(l['b'])
        m.step_t = d['step_t']; return m

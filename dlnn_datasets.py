"""Dataset generation for DLNN playground"""
import numpy as np


def _norm(X):
    mn = X.min(0); mx = X.max(0)
    rng = np.maximum(mx - mn, 1e-8)
    return (X - (mn+mx)/2) / (rng/2)


def spiral(n=300, noise=0.12, n_classes=3):
    X, Y = [], []
    per = n // n_classes
    for c in range(n_classes):
        for i in range(per):
            r = i / per
            t = (i/per)*4*np.pi + 2*np.pi*c/n_classes
            X.append([r*np.sin(t)+np.random.randn()*noise,
                       r*np.cos(t)+np.random.randn()*noise])
            Y.append(c)
    X = np.array(X, dtype=np.float32)
    return _norm(X), np.array(Y, dtype=np.int32), n_classes


def xor(n=300, noise=0.08):
    x1 = np.random.uniform(-1,1,n).astype(np.float32)
    x2 = np.random.uniform(-1,1,n).astype(np.float32)
    Y  = ((x1>0)^(x2>0)).astype(np.int32)
    X  = np.stack([x1+np.random.randn(n)*noise,
                   x2+np.random.randn(n)*noise], axis=1)
    return X, Y, 2


def circles(n=300, noise=0.08):
    t  = np.random.uniform(0, 2*np.pi, n)
    r  = np.where(np.random.rand(n)<0.5, 0.3, 0.9)
    X  = np.stack([r*np.cos(t)+np.random.randn(n)*noise,
                   r*np.sin(t)+np.random.randn(n)*noise], axis=1).astype(np.float32)
    Y  = (r>0.6).astype(np.int32)
    return X, Y, 2


def moons(n=300, noise=0.1):
    h = n // 2
    t = np.random.uniform(0, np.pi, h)
    X0 = np.stack([np.cos(t), np.sin(t)], 1)
    X1 = np.stack([1-np.cos(t), 0.5-np.sin(t)], 1)
    X  = np.vstack([X0, X1]).astype(np.float32)
    X += np.random.randn(*X.shape).astype(np.float32) * noise
    Y  = np.array([0]*h + [1]*h, dtype=np.int32)
    return _norm(X), Y, 2


def gaussian(n=300, noise=0.2, n_classes=4):
    centers = np.array([[-0.7,-0.7],[0.7,0.7],[-0.7,0.7],[0.7,-0.7]])[:n_classes]
    per = n // n_classes
    X, Y = [], []
    for c, ctr in enumerate(centers):
        X.append(np.random.randn(per,2)*noise + ctr)
        Y += [c]*per
    X = np.vstack(X).astype(np.float32)
    return _norm(X), np.array(Y, dtype=np.int32), n_classes


def checkerboard(n=300, noise=0.03):
    X = np.random.uniform(-1,1,(n,2)).astype(np.float32)
    Y = ((np.floor(X[:,0]*2)+np.floor(X[:,1]*2))%2).astype(np.int32)
    X += np.random.randn(*X.shape).astype(np.float32)*noise
    return X, Y, 2


REGISTRY = {
    'spiral':      spiral,
    'xor':         xor,
    'circles':     circles,
    'moons':       moons,
    'gaussian':    gaussian,
    'checkerboard':checkerboard,
}


def get(name, noise=None, n_classes=None, n=300):
    fn = REGISTRY[name]
    import inspect
    sig = inspect.signature(fn)
    kwargs = {}
    if 'noise' in sig.parameters and noise is not None:
        kwargs['noise'] = float(noise)
    if 'n_classes' in sig.parameters and n_classes is not None:
        kwargs['n_classes'] = int(n_classes)
    kwargs['n'] = n
    return fn(**kwargs)

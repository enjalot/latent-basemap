"""Canonical random-feature maps and centered ridge fits for shared tile charts."""
import numpy as np

WIDTH = 256
FEATURES = 256


def features(torch, x, projection, bandwidth, arm):
    n, d = x.shape
    assert n <= WIDTH and projection.shape == (d, FEATURES)
    padded = torch.zeros((WIDTH, d), dtype=torch.float32, device='cuda')
    padded[:n] = x
    if arm == 'linear':
        result = (padded @ projection)/np.sqrt(FEATURES)
    else:
        assert arm in ('rff1', 'rff2')
        scale = torch.ones(WIDTH, dtype=torch.float32, device='cuda')
        scale[:n] = bandwidth*(2 if arm == 'rff2' else 1)
        angle = (padded @ projection[:, :FEATURES//2])/scale[:, None]
        result = torch.cat((torch.cos(angle), torch.sin(angle)), dim=1)/np.sqrt(FEATURES//2)
    return result[:n]


def ridge(phi, target, fraction=.01):
    phi, target = np.asarray(phi, np.float64), np.asarray(target, np.float64)
    mean = phi.mean(axis=0)
    center = target.mean(axis=0)
    a, b = phi-mean, target-center
    gram = a.T@a
    penalty = max(float(np.trace(gram))*fraction/phi.shape[1], 1e-12)
    coefficient = np.linalg.solve(gram+penalty*np.eye(phi.shape[1]), a.T@b)
    prediction = a@coefficient+center
    residual = float(np.sum((prediction-target)**2))
    variance = float(np.sum(b*b))
    return coefficient, dict(penalty=penalty, residual_sum_squares=residual,
        target_sum_squares=variance, training_r2=1-residual/max(variance, 1e-24))


def predict(torch, phi, coefficient):
    n, width = phi.shape
    assert n <= WIDTH and width == FEATURES and coefficient.shape == (n, FEATURES, 2)
    p = torch.zeros((WIDTH, FEATURES), dtype=torch.float64, device='cuda')
    c = torch.zeros((WIDTH, FEATURES, 2), dtype=torch.float64, device='cuda')
    p[:n], c[:n] = phi.double(), coefficient
    return torch.bmm(p[:, None], c)[:n, 0]


def direction(prediction, anchor_prediction, scale2):
    delta = np.asarray(prediction, np.float64)-np.asarray(anchor_prediction, np.float64)
    scale2 = np.asarray(scale2, np.float64)
    denominator = np.sqrt(np.maximum(scale2, 1e-24)+np.sum(delta*delta, axis=1))
    return np.where((scale2 > 1e-24)[:, None], delta/denominator[:, None], 0.)

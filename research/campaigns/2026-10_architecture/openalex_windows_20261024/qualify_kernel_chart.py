"""Independent feature, augmented least-squares and request-isolation witnesses."""
from .common import *
from .prepare import setup
from .kernel_chart_core import features, ridge, predict, direction, FEATURES
import numpy as np


def run():
    torch = setup()
    rng = np.random.default_rng(36024)
    x = rng.normal(size=(73, 23)).astype(np.float32)
    x[1] = x[0]
    projection = rng.normal(size=(23, FEATURES)).astype(np.float32)
    bandwidth = rng.uniform(.7, 2., len(x)).astype(np.float32)
    bandwidth[1] = bandwidth[0]
    target = rng.normal(size=(len(x), 2))
    tp = torch.from_numpy(projection).cuda()
    records = []
    for arm in ('linear', 'rff1', 'rff2'):
        def feature(rows):
            return features(torch, torch.from_numpy(x[rows].copy()).cuda(), tp,
                torch.from_numpy(bandwidth[rows].copy()).cuda(), arm).cpu().numpy()
        rows = np.arange(len(x))
        phi = feature(rows)
        np.testing.assert_array_equal(feature(rows[::-1]), phi[::-1])
        for row in [0, 36, 72]:
            np.testing.assert_array_equal(feature(np.array([row]))[0], phi[row])
        np.testing.assert_array_equal(phi[0], phi[1])
        if arm == 'linear':
            expected = x.astype(np.float64)@projection.astype(np.float64)/np.sqrt(FEATURES)
        else:
            angle = (x.astype(np.float64)@projection[:, :128].astype(np.float64))/(bandwidth[:, None]*(2 if arm == 'rff2' else 1))
            expected = np.c_[np.cos(angle), np.sin(angle)]/np.sqrt(128)
            np.testing.assert_allclose(np.sum(expected*expected, axis=1), 1., atol=1e-14)
            assert abs(expected[2]@expected[3]-np.cos(angle[2]-angle[3]).mean()) < 1e-14
        feature_error = float(np.max(abs(phi-expected)))
        assert feature_error < 2e-5
        coef, detail = ridge(phi, target)
        a = np.asarray(phi, np.float64)-phi.astype(np.float64).mean(axis=0)
        b = target-target.mean(axis=0)
        augmented = np.r_[a, np.sqrt(detail['penalty'])*np.eye(FEATURES)]
        rhs = np.r_[b, np.zeros((FEATURES, 2))]
        expected_coef = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
        ridge_error = float(np.max(abs(coef-expected_coef)))
        assert ridge_error < 1e-8
        constant, _ = ridge(phi, np.ones((len(x), 2)))
        assert not constant.any()
        def evaluate(rows):
            p = torch.from_numpy(feature(rows)).cuda()
            c = torch.from_numpy(np.broadcast_to(coef, (len(rows), FEATURES, 2)).copy()).cuda()
            return predict(torch, p, c).cpu().numpy()
        prediction = evaluate(rows)
        np.testing.assert_array_equal(evaluate(rows[::-1]), prediction[::-1])
        for row in [0, 36, 72]:
            np.testing.assert_array_equal(evaluate(np.array([row]))[0], prediction[row])
        projection_error = float(np.max(abs(prediction-phi.astype(np.float64)@coef)))
        assert projection_error < 1e-10
        zero = direction(prediction, prediction, np.ones(len(x)))
        assert not zero.any()
        moved = direction(prediction, prediction[::-1], np.ones(len(x)))
        assert np.isfinite(moved).all() and (np.linalg.norm(moved, axis=1) <= 1).all()
        assert not direction(prediction, prediction[::-1], np.zeros(len(x))).any()
        records.append(dict(arm=arm, fp64_feature_max_error=feature_error,
            augmented_ridge_max_error=ridge_error, fp64_prediction_max_error=projection_error))
    write(ROOT/'reports/round36-kernel-qualification-v1.json', dict(status='passed', records=records,
        single_permuted_features_and_predictions_bitwise=True, duplicate_and_constant_fixtures=True,
        cosine_kernel_identity_checked=True, zero_anchor_and_radial_cap_verified=True,
        core=bind(Path(__file__).with_name('kernel_chart_core.py')), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round36-v1.json'), completed_utc=now()))
    print('KERNEL CHART QUALIFIED', flush=True)


if __name__ == '__main__':
    run()

"""CaP application. A host provides arm binding and consumes the returned request."""


def prepare(right_arm, p_est, q_pref):
    request = right_arm.prepare_grasp(
        position_hint_W=p_est,
        orientation_hint_W=q_pref,
        intent="sphere_top",
    )
    return request

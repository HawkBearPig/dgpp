"""Classify GLM target tokens by role before cropping any session."""

import torch


def masks(ids):
    active = False
    call = False
    reasoning = False
    labels = []
    for t in ids.tolist():
        if 154826 <= t <= 154829 or t == 154820:
            active = t == 154828
            call = reasoning = False
            labels.append(0)
            continue
        if active:
            if t == 154843:
                call = True
            if t == 154841:
                reasoning = True
            labels.append(3 if call else 2 if reasoning else 1)
            if t == 154844:
                call = False
            if t == 154842:
                reasoning = False
        else:
            labels.append(0)
    return torch.tensor(labels)


def role_masks(ids):
    """Extend assistant labels with preamble, system, user, observation and boundary."""
    roles = {154826: 5, 154827: 6, 154828: 0, 154829: 7, 154820: 4}
    role = 4
    labels = masks(ids)
    for i, token in enumerate(ids.tolist()):
        if token in roles:
            role = roles[token]
            labels[i] = 8
        elif role:
            labels[i] = role
    return labels

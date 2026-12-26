def choose_with_hysteresis(frames, margin=0.12):
    current = None
    pending = None
    count = 0
    switches = []
    for scores in frames:
        best_id, best_score = max(scores.items(), key=lambda kv: kv[1])
        current_score = scores.get(current, 0.0) if current is not None else -1.0
        if current is None:
            current = best_id
        elif best_id != current and best_score >= current_score + margin:
            if pending == best_id:
                count += 1
            else:
                pending, count = best_id, 1
            if count >= 2:
                current = best_id
                pending, count = None, 0
                switches.append(current)
        else:
            pending, count = None, 0
    return current, switches

def test_weak_reaction_does_not_switch_subject():
    current, switches = choose_with_hysteresis([
        {1: .80, 2: .70},
        {1: .78, 2: .76},
        {1: .75, 2: .77},
    ])
    assert current == 1
    assert switches == []

def test_persistent_stronger_speaker_switches():
    current, switches = choose_with_hysteresis([
        {1: .80, 2: .40},
        {1: .50, 2: .78},
        {1: .46, 2: .82},
        {1: .42, 2: .84},
    ])
    assert current == 2
    assert switches == [2]

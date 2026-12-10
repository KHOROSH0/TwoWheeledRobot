"""Планирование движения дифференциального робота по § 11 Balkcom и Mason."""

from math import asin, atan2, cos, hypot, isclose, isfinite, pi, remainder, sin, sqrt, tan, tau


def opt_bvdd(x, y, theta, b=0.5):
    """Вернуть (действия, время) для перехода (x, y, theta) -> (0, 0, 0).

    b — половина расстояния между колёсами. Угол theta задаётся в радианах.
    Действие — пара (буква, величина): F/B — путь вперёд/назад,
    L/R — угол поворота налево/направо в радианах.
    Скорость на прямой по модулю равна 1, скорость поворота — 1/b.
    Если оптимальных манёвров несколько, возвращается один.
    """
    if not all(map(isfinite, (x, y, theta, b))) or b <= 0:
        raise ValueError("Нужны конечные x, y, theta и положительное b.")

    theta %= tau
    if x == 0 and y == 0:
        if theta == 0:
            return [], 0.0
        turn = ("R", theta) if theta <= pi else ("L", tau - theta)
        return [turn], b * turn[1]

    # T3: отражение относительно оси x.
    reflected_x_axis = theta > pi
    if reflected_x_axis:
        y, theta = -y, tau - theta

    # T2: отражение относительно прямой под углом theta/2.
    # Угол по модулю pi задаёт направление прямой через старт и цель.
    reversed_order = atan2(y, x) % pi > (theta + pi) / 2
    if reversed_order:
        c, s = cos(theta), sin(theta)
        x, y = c * x + s * y, s * x - c * y

    # T1: центральная симметрия. Берём представителя с y >= 0.
    swapped_straights = y < 0 or (y == 0 and x < 0)
    if swapped_straights:
        x, y = -x, -y

    r = hypot(x, y)
    zeta = atan2(y, x)

    # Четыре ветви § 11. Пороговые длины переведены из координат
    # псевдокода в координаты модели с межколёсным расстоянием 2*b.
    if zeta <= theta:
        actions = [("R", theta - zeta), ("B", r), ("R", zeta)]
    elif y <= 4 * b * sin(theta / 2) ** 2:
        backward = y / sin(theta)
        forward = backward * cos(theta) - x
        actions = [("B", backward), ("R", theta), ("F", forward)]
    elif r >= 2 * b * tan(zeta / 2):
        actions = [("L", zeta - theta), ("B", r), ("R", zeta)]
    else:
        # y = 2*b*(1 - cos(phi)). Форма с asin точнее для малых углов.
        phi = 2 * asin(sqrt(y / (4 * b)))
        backward = 2 * b * tan(phi / 2)
        forward = backward * cos(phi) - x
        actions = [
            ("L", phi - theta), ("B", backward), ("R", phi), ("F", forward)
        ]

    # Обратные преобразования управления: tau_1, tau_2, tau_3.
    if swapped_straights:
        swap = {"F": "B", "B": "F"}
        actions = [(swap.get(move, move), amount) for move, amount in actions]
    if reversed_order:
        actions.reverse()
    if reflected_x_axis:
        swap = {"L": "R", "R": "L"}
        actions = [(swap.get(move, move), amount) for move, amount in actions]

    # В граничных конфигурациях некоторые действия имеют нулевую длину.
    actions = [(move, amount) for move, amount in actions if amount > 0]
    time = sum(amount * b if move in ("L", "R") else amount
               for move, amount in actions)
    return actions, time


def single_straight_bvdd(x, y, theta, b=0.5, *, ccw_only=False):
    """Вернуть (действия, время) для манёвра с одной прямой до (0, 0, 0).

    По умолчанию выбираются кратчайшие повороты и лучшее направление
    движения. При ccw_only=True оба поворота выполняются налево (TCCW).
    """
    if not all(map(isfinite, (x, y, theta, b))) or b <= 0:
        raise ValueError("Нужны конечные x, y, theta и положительное b.")

    def turn(delta):
        angle = delta % tau if ccw_only else remainder(delta, tau)
        return ("L" if angle >= 0 else "R", abs(angle))

    distance = hypot(x, y)
    if distance == 0:
        action = turn(-theta)
        return ([action] if action[1] else []), b * action[1]

    # При движении назад робот смотрит от цели к старту.
    backward_heading = atan2(y, x)
    candidates = []
    for move, heading in (("B", backward_heading), ("F", backward_heading + pi)):
        first = turn(heading - theta)
        last = turn(-heading)
        actions = [action for action in (first, (move, distance), last) if action[1]]
        time = distance + b * (first[1] + last[1])
        candidates.append((actions, time))

    backward, forward = candidates
    if forward[1] < backward[1] and not isclose(forward[1], backward[1], rel_tol=1e-14):
        return forward
    return backward


def simulate_actions(x, y, theta, actions):
    """Вернуть старт и конфигурацию после каждого действия."""
    poses = [(x, y, theta)]
    for move, amount in actions:
        if move in ("L", "R"):
            theta = remainder(theta + (amount if move == "L" else -amount), tau)
        elif move in ("F", "B"):
            distance = amount if move == "F" else -amount
            x += distance * cos(theta)
            y += distance * sin(theta)
        else:
            raise ValueError(f"Неизвестное действие: {move}")
        poses.append((x, y, theta))
    return poses


def plot_plans(start, plans):
    """Показать траектории центров, ориентации корпуса и повороты на месте."""
    import matplotlib.pyplot as plt
    from math import degrees

    fig, panels = plt.subplots(1, len(plans), squeeze=False, sharex=True, sharey=True,
                               figsize=(4.5 * len(plans), 6), layout="constrained")
    for ax, (name, (actions, time)) in zip(panels[0], plans):
        poses = simulate_actions(*start, actions)
        xs, ys, _ = zip(*poses)
        span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
        radius = 0.065 * span
        ax.plot(xs, ys, color="#31455c", lw=2)
        for (move, amount), (x, y, angle), (u, v, _) in zip(actions, poses, poses[1:]):
            if move in ("F", "B"):
                dx, dy = u - x, v - y
                ax.annotate("", (x + .58*dx, y + .58*dy), (x + .42*dx, y + .42*dy),
                            arrowprops=dict(arrowstyle="-|>", color="#31455c"))
                continue

            # Дуга показывает изменение ориентации вокруг неподвижного центра.
            sweep = amount if move == "L" else -amount
            angles = [angle + sweep * i / 80 for i in range(81)]
            arc_x = [x + radius * cos(a) for a in angles]
            arc_y = [y + radius * sin(a) for a in angles]
            color = "#994c00"
            ax.plot(arc_x, arc_y, color=color)
            ax.annotate("", (arc_x[-1], arc_y[-1]), (arc_x[-5], arc_y[-5]),
                        arrowprops=dict(arrowstyle="-|>", color=color, shrinkA=0, shrinkB=0))
            direction = "влево" if move == "L" else "вправо"
            ax.annotate(f"{degrees(amount):.1f}° {direction}", (x, y),
                        xytext=(8, -18), textcoords="offset points", color=color, fontsize=9)

        for pose, label, color, marker in (
            (poses[0], "Старт", "#008466", "o"), (poses[-1], "Финиш", "#a42c55", "s")
        ):
            x, y, angle = pose
            ax.plot(x, y, marker=marker, color=color, label=label, markersize=5)
            tip = (x + 2*radius*cos(angle), y + 2*radius*sin(angle))
            ax.annotate("", tip, (x, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
            ax.update_datalim([tip])
        ax.margins(0.25)
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlabel="x", title=f"{name}\nT = {time:.5f}")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2)
    panels[0, 0].set_ylabel("y")
    return fig


if __name__ == "__main__":
    from math import degrees

    start = (-0.2, 1.0, pi / 4)
    b = 0.5
    plans = (
        ("Оптимальный манёвр", opt_bvdd(*start, b=b)),
        ("Лучший манёвр с одной прямой", single_straight_bvdd(*start, b=b)),
        ("Экстремаль TCCW", single_straight_bvdd(*start, b=b, ccw_only=True)),
    )
    labels = {"F": "Вперёд", "B": "Назад", "L": "Налево", "R": "Направо"}
    for name, (actions, time) in plans:
        print(f"\n{name}")
        for move, amount in actions:
            if move in ("L", "R"):
                print(f"{labels[move]} на {degrees(amount):.3f}°")
            else:
                print(f"{labels[move]} на {amount:.5f}")
        print(f"Время: {time:.5f}")
        end = simulate_actions(*start, actions)[-1]
        print("Конечная конфигурация:", tuple(round(value, 9) or 0.0 for value in end))

    import matplotlib.pyplot as plt
    plot_plans(start, plans)
    plt.show()

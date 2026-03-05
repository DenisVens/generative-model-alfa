import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

# === НАСТРОЙКИ ===
# Убедись, что файл лежит в той же папке, или укажи полный путь
FILE_NAME = 'HumanML3D-main/HumanML3D/new_joints/012314.npy'
FPS = 60  # Скорость анимации

# === КАРТА СУСТАВОВ (SMPL 22 joints) ===
# Это инструкция, какие точки соединять линиями, чтобы получился человек
skeleton_connections = [
    (0, 1), (0, 2), (0, 3),  # Таз -> Бедра и Спина
    (1, 4), (2, 5),  # Бедра -> Колени
    (4, 7), (5, 8),  # Колени -> Лодыжки
    (7, 10), (8, 11),  # Лодыжки -> Ступни
    (3, 6), (6, 9), (9, 12),  # Спина -> Грудь -> Шея -> Голова
    (9, 13), (9, 14),  # Грудь -> Плечи
    (13, 16), (14, 17),  # Плечи -> Локти
    (16, 18), (17, 19),  # Локти -> Запястья
    (18, 20), (19, 21)  # Запястья -> Ладони
]


def update(frame, motion, lines, title):
    current_pose = motion[frame]  # Берем текущий кадр

    for line, connection in zip(lines, skeleton_connections):
        start = current_pose[connection[0]]
        end = current_pose[connection[1]]

        # В HumanML3D обычно Y - это высота.
        # Matplotlib 3D: (x, z, y) - так часто выглядит лучше для восприятия
        line.set_data([start[0], end[0]], [start[2], end[2]])
        line.set_3d_properties([start[1], end[1]])

    title.set_text(f'Frame: {frame}/{len(motion)}')
    return lines


def visualize_motion(file_path):
    if not os.path.exists(file_path):
        print(f"Файл {file_path} не найден. Проверь путь!")
        return

    # Загружаем данные
    motion = np.load(file_path)

    # Проверка размерности
    print(f"Файл загружен. Shape: {motion.shape}")
    if motion.ndim == 3:
        pass  # Все ок, формат (Frames, 22, 3)
    elif motion.ndim == 2:
        # Если вдруг формат (Frames, 66), превращаем в (Frames, 22, 3)
        print("Решейпим массив из (N, 66) в (N, 22, 3)")
        motion = motion.reshape(motion.shape[0], 22, 3)

    # Настройка сцены
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Фиксируем камеру, чтобы она не прыгала
    # Находим центр движения
    root_pos = motion[:, 0, :]  # Траектория таза
    mid_x = np.mean(root_pos[:, 0])
    mid_z = np.mean(root_pos[:, 2])

    # Ставим границы (радиус 1.5 метра вокруг центра)
    R = 1.5
    ax.set_xlim3d([mid_x - R, mid_x + R])
    ax.set_ylim3d([mid_z - R, mid_z + R])
    ax.set_zlim3d([0, 2])  # Высота от 0 до 2 метров

    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_zlabel('Y (Высота)')

    # Создаем объекты линий (кости)
    lines = [ax.plot([], [], [], 'purple', linewidth=2)[0] for _ in skeleton_connections]
    title = ax.set_title('Loading...')

    print("Запускаю анимацию...")
    ani = FuncAnimation(fig, update, frames=len(motion), fargs=(motion, lines, title),
                        interval=1000 / FPS, blit=False)

    plt.show()


if __name__ == "__main__":
    visualize_motion(FILE_NAME)
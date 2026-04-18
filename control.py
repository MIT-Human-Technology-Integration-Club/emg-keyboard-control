
"""
Script for controlling keyboard using OpenBCI Ganglion board.

Default mappings are:
    - Channel 1 = w
    - Channel 2 = a
    - Channel 3 = s
    - Channel 4 = d

Default thresholds for keystroke detection are 75. Increase threshold to reduce sensitivity.
"""

################################################################################
# IMPORTS
################################################################################

from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from pynput.keyboard import Controller

################################################################################
# CONSTANTS
################################################################################

KEY_MAP = ['w', 'a', 's', 'd']
THRESHOLDS = [75, 75, 75, 75] # thresholds for EMG mean absolute value when detecting keystrokes

################################################################################
# MAIN
################################################################################

def main():
    """
    Set up the connection to the Ganglion board and begin keystroke detection loop. 
    """

    params = BrainFlowInputParams()
    board_id = BoardIds.GANGLION_NATIVE_BOARD
    sampling_rate = BoardShim.get_sampling_rate(board_id)
    eeg_channels = BoardShim.get_eeg_channels(board_id)

    board = BoardShim(board_id, params)
    board.prepare_session()
    board.start_stream()

    keyboard = Controller()
    states = [False, False, False, False]

    # rolling buffer for plotting
    buffer_len = sampling_rate * 3
    plot_buffers = [deque(iterable=[0.0]*buffer_len, maxlen=buffer_len) for _ in eeg_channels]

    fig, axes = plt.subplots(len(eeg_channels), 1, figsize=(10, 8), sharex=True)
    lines = [ax.plot(np.arange(buffer_len), np.zeros(buffer_len), lw=1)[0] for ax in axes]

    def update(frame):
        new_data = board.get_board_data() # get data
        if new_data.shape[1] > 0:
            for i, channel in enumerate(eeg_channels):
                plot_buffers[i].extend(new_data[channel])

                # signal processing via mean absolute value
                raw_signal = np.array(plot_buffers[i])[-30:]
                mav = np.mean(np.abs(raw_signal - np.mean(raw_signal)))

                # hold key if the MAV is above the threshold set for that channel
                if mav > THRESHOLDS[i]:
                    if not states[i]:
                        keyboard.press(KEY_MAP[i])
                        states[i] = True
                        print(f"HOLDING: {KEY_MAP[i].upper()} (Ch {i+1} MAV: {mav:.2f})")

                # otherwise un-hold the key
                else:
                    if states[i]:
                        keyboard.release(KEY_MAP[i])
                        states[i] = False
                        print(f"RELEASED: {KEY_MAP[i].upper()}")

        # refresh the plot
        for i, line in enumerate(lines):
            y_data = np.array(plot_buffers[i])
            y_data = y_data - np.mean(y_data) # remove DC to keep the plot visible
            line.set_ydata(y_data)
            axes[i].set_ylim(-100, 100)

        return lines

    try:
        ani = FuncAnimation(fig, update, interval=50, blit=True, cache_frame_data=False)
        plt.show()
    finally:
        board.stop_stream()
        board.release_session()
        print("Session Ended.")


################################################################################
# ENTRY POINT
################################################################################

if __name__ == "__main__":
    main()

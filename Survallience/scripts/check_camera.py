"""Simple camera diagnostic script for Windows.

Run this in PowerShell to probe indices 0..5 and print which devices can be opened.
It tries CAP_DSHOW and CAP_MSMF (if available) then falls back to default.
"""
import cv2
import time

def available_backends():
    backends = []
    if hasattr(cv2, 'CAP_DSHOW'):
        backends.append(('CAP_DSHOW', cv2.CAP_DSHOW))
    if hasattr(cv2, 'CAP_MSMF'):
        backends.append(('CAP_MSMF', cv2.CAP_MSMF))
    backends.append(('CAP_ANY', cv2.CAP_ANY))
    return backends


def probe(max_index=5):
    backends = available_backends()
    for idx in range(0, max_index + 1):
        print(f"Probing index {idx} ...")
        for name, backend in backends:
            try:
                cap = cv2.VideoCapture(idx, backend)
            except Exception:
                cap = cv2.VideoCapture(idx)
            time.sleep(0.2)
            ok = cap.isOpened()
            print(f"  backend={name:8} opened={ok}")
            try:
                cap.release()
            except Exception:
                pass

if __name__ == '__main__':
    probe(5)

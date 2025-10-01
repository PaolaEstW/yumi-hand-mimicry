[README (9).md](https://github.com/user-attachments/files/22649918/README.9.md)
# ABB YuMi Hand Mimicry 🤖✋

This project demonstrates how the **ABB YuMi collaborative robot** can mimic human hand movements in **real time** using **computer vision** and **inverse kinematics**.  
By combining **MediaPipe hand tracking** with the **Robotics Toolbox for Python**, YuMi follows the operator’s hand positions in a dual-arm configuration.

---

## 🚀 Overview
- `followMyHand.ipynb`: Notebook prototype for hand pose estimation and trajectory mapping.
- `yumiDosBrazos.py`: Main script connecting webcam hand tracking with YuMi dual-arm control.
- Uses inverse kinematics to position both arms relative to detected hand coordinates.
- Snapshots of robot states saved to CSV for later analysis.

---

## 🛠️ Tech Stack
- **Robot**: ABB YuMi
- **Computer Vision**: MediaPipe
- **Robotics Libraries**: Robotics Toolbox for Python, SpatialMath
- **Programming**: Python, Jupyter Notebook
- **Other Tools**: OpenCV, NumPy, Pandas

---

## ✨ Features
- Real-time hand pose detection with MediaPipe.
- Dual-arm mimicry: left and right hands mapped to YuMi’s corresponding arms.
- Inverse kinematics for calculating joint configurations.
- Snapshot logging of robot joint states and end-effector positions.

---

## 📂 Repo Structure
```
yumi-hand-mimicry/
├── followMyHand.ipynb      # Jupyter notebook prototype
├── yumiDosBrazos.py        # Dual-arm control script
├── docs/
│   └── demo.gif            # Example of YuMi mimicry (add image here)
└── README.md
```

---

## 📸 Demo
(*Add a GIF or screenshot of YuMi replicating human hand movements here*)

---

## 🔮 Next Steps
- Improve precision with 3D hand pose estimation.
- Add gesture-based command triggers.
- Integrate multiple cameras for robustness.

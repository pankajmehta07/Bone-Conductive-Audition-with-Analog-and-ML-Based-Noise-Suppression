# Bone Conductive Audition with Analog and ML-Based Noise Suppression

A project that combines analog signal conditioning with lightweight machine learning to detect transient noises and improve speech listening through a bone conduction transducer.

## Project Overview

The system captures ambient sound using a MEMS microphone, filters the speech range of approximately 100 Hz to 3.4 kHz, and converts the signal to digital data using an STM32F411 microcontroller. A small GRU-based neural network identifies sudden transient sounds such as door slams or impacts and briefly mutes the audio output. The processed signal is amplified and delivered through a bone conduction actuator without blocking the user's ear canals.

## System Block Diagram

![System Block Diagram](Documentation/src/images/blockDiagram.png)

## Main Components

- Analog MEMS microphone
- OPA1612 active band-pass filter
- STM32F411 microcontroller
- GRU-based transient noise detector
- MAX98306 Class-D amplifier
- Bone conduction transducer
- KiCad circuit and PCB design

## PCB and Schematic

The following previews are generated automatically from the KiCad files whenever the project is updated.

### Schematic

![Schematic](https://github.com/pankajmehta07/Bone-Conductive-Audition-with-Analog-and-ML-Based-Noise-Suppression/blob/renders/schematic.svg?raw=true)

### PCB Views

| Front | Back |
| :---: | :---: |
| ![PCB Front](https://github.com/pankajmehta07/Bone-Conductive-Audition-with-Analog-and-ML-Based-Noise-Suppression/blob/renders/pcb_front.svg?raw=true) | ![PCB Back](https://github.com/pankajmehta07/Bone-Conductive-Audition-with-Analog-and-ML-Based-Noise-Suppression/blob/renders/pcb_back.svg?raw=true) |

| 3D Top | 3D Bottom | 3D Isometric |
| :---: | :---: | :---: |
| ![PCB 3D Top](https://github.com/pankajmehta07/Bone-Conductive-Audition-with-Analog-and-ML-Based-Noise-Suppression/blob/renders/pcb_3d_top.png?raw=true) | ![PCB 3D Bottom](https://github.com/pankajmehta07/Bone-Conductive-Audition-with-Analog-and-ML-Based-Noise-Suppression/blob/renders/pcb_3d_bottom.png?raw=true) | ![PCB 3D Isometric](https://github.com/pankajmehta07/Bone-Conductive-Audition-with-Analog-and-ML-Based-Noise-Suppression/blob/renders/pcb_3d_iso.png?raw=true) |

## Project Documentation

- [Final Project Report](Documentation/main.pdf)
- [LaTeX Source](Documentation/main.tex)
- [Proposal](Documentation/1_proposal.md)
- [Progress Report](Documentation/2_progress.md)
- [Final Report Source](Documentation/3_final.md)

## Repository Structure

- `BoneConduction_KiCAD_Circuits/` — KiCad schematic and PCB files
- `Documentation/` — LaTeX report, figures, and report source files
- `.github/workflows/kicad-renders.yml` — Automatic PCB and schematic renderer

## Project Team

- [Aradhya Dhungel](https://github.com/uwantwater)
- [Inisha Maharjan](https://github.com/Inisha08)
- [Nischal Dangol](https://github.com/Nischal-D)
- [Pankaj Kumar Mehta](https://github.com/pankajmehta07)

**Institution:** Department of Electronics and Computer Engineering, Thapathali Campus, Tribhuvan University

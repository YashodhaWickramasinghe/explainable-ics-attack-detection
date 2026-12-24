Explainable Cyber-Physical Attack Detection in Industrial Control Systems

In one water distribution experiment, a surge in network traffic delayed the opening of a valve, so Tank 6 started filling late. A faulty pump caused a similar delay in Tank 5. I investigated how combining network traffic with physical sensor readings can help detect cyber-physical attacks in industrial control systems (ICS).

I developed this project for my MSc in Cybersecurity and Digital Forensics at the University of Huddersfield. I used data from a hardware-in-the-loop Water Distribution Testbed (WDT), which records both network communications and the behaviour of pumps, valves and water tanks.

One challenge was matching the two data sources. The network logs contained over 1,000 packets per second, while the physical system recorded its state once per second. I used Wireshark to inspect packet captures and Python’s Scapy library to extract 16 additional network features, including packet sizes, TCP flag counts and Modbus requests and responses. I then aligned the network features with the corresponding sensor readings at one-second intervals. I applied a Savitzky-Golay filter to reduce noise in the sensor readings.

I built a stacked ensemble that combines a Random Forest, a Support Vector Machine and a one-dimensional convolutional neural network. An XGBoost classifier uses the predictions from these three models alongside the original features to classify each observation as an attack or normal operation. I compared the ensemble with six individual classifiers, examining how often each model missed attacks or raised false alarms.

To understand why the model flagged a particular observation, I used Local Interpretable Model-agnostic Explanations (LIME). In one example, the number of ARP packets and the pressure reading from Tank 8 both contributed to an attack prediction. The explanation also showed which readings supported normal operation, giving an analyst a starting point for investigating the alert.

I also built an automated alert prototype and demonstrated it using simulated traffic and sensor data. The scenarios included denial-of-service attacks, network scanning, man-in-the-middle attacks and physical equipment faults.

Future work could extend the prototype to distinguish equipment faults from cyberattacks and test how well it performs on data collected from a wider range of industrial systems.

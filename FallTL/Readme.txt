File name format:
<ADL OR FALL_CODE>_<BODY_PART_CODE>_<TRIAL_NO>.csv

Activities of Daily Living (ADLs):
 
+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+
| Code | Activity                                                                                                                                                |
+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+
| D01  | Stand still for a moment.                                                                                                                               |
| D02  | Sit still for a moment.                                                                                                                                 |
| D03  | Lie still for a moment.                                                                                                                                 |
| D04  | Lie still on your side for a moment.                                                                                                                    |
| D05  | Stand still for a moment, walk slowly for a short distance, then stand still again.                                                                     |
| D06  | Stand still for a moment, walk uphill slowly for a short distance, then stand still again.                                                              |
| D07  | Stand still for a moment, jog for a short distance, then stand still again.                                                                             |
| D08  | Stand still for a moment, slowly lie down in a supine position, and stay still for a while.                                                             |
| D09  | Lie still for a moment, then slowly move to an upright standing position and remain still.                                                              |
| D10  | Stand still for a moment, bend over slowly to pick up an object with your left hand, then return to a standing position and remain still.               |
| D11  | Stand still for a moment, slowly sit down on a chair, and sit upright for a moment.                                                                     |
| D12  | Sit upright for a moment, slowly stand up, and remain standing for a moment.                                                                            |
+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+

Activities of Falls:

+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+
| Code | Activity                                                                                                                                                |
|      | Starting Movements                                                | Fall Directions                                  | Ending Movements                 |
+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+
| F01  | Standing posture                                                  | F, B, L                                               | R, W                        |
| F02  | Sitting posture                                                   | F, B, L                                               | R, W                        |
+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+
| F03  | Walking                                                           | F, B, L                                               | R, W                        |
| F04  | Trying to stand up                                                | F, B, L                                               | R, W                        |
| F05  | Trying to sit down                                                | F, B, L                                               | R, W                        |
| F06  | Picking up                                                        | F, L                                                  | R, W                        |
+------+---------------------------------------------------------------------------------------------------------------------------------------------------------+
* For fall directions, F refers to forward fall, B refers to backward fall, and L refers to lateral fall. For ending movements, R refers to recovery, and W refers to without recovery.
* For example, fall code "F01FR" refers to "Standing posture, forward fall, recovery".


Body Part Code:

+----------+---------------+
| Code     | Body Part     |
+----------+---------------+
| FC       | Front chest   |
| BW       | Back waist    |
| LW       | Left forearm  |
| RW       | Right forearm |
| LT       | Left thigh    |
| RT       | Right thigh   |
| LA       | Left shank    |
| RA       | Right shank   |
+----------+---------------+


For all fall-related files, each time step includes a Label column with four categorical annotations:
- S (Starting Movements): The period of normal daily activity prior to the onset of the fall.
- Pre-I (Pre-Impact): The phase from the starting of the fall to the moment of ground impact.
- Post-I (Post-Impact): The interval following impact until the beginning of recovery.
- R (Recovery): The recovery phase after the fall.
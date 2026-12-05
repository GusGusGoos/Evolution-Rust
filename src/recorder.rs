//! `CreatureRecorder` port.
//!
//! Evidence: `extracted/src/CreatureRecorder.cs` and `Creature.cs` Update().
//! Samples are taken at 30 Hz for `min(10, simulationTime)` seconds, with the
//! ±1/150 s tolerance from `shouldRecordNewSample` (so frame pacing does not
//! drift). Joint positions are world-space joint centres; muscle forces are
//! positive for CONTRACT and negative for EXPAND.

use macroquad::prelude::Vec2;

use crate::data::gallery::MovementData;

pub const SAMPLES_PER_SECOND: usize = 30;

pub struct Recorder {
    capacity: usize,
    timestamps: Vec<f32>,
    joint_positions: Vec<Vec<Vec2>>,
    muscle_forces: Vec<Vec<f32>>,
    valid: usize,
    next: usize,
    first_time: f32,
}

impl Recorder {
    pub fn new(duration_seconds: i32, joints: usize, muscles: usize) -> Self {
        let capacity = SAMPLES_PER_SECOND * duration_seconds.max(0) as usize;
        Self {
            capacity,
            timestamps: vec![0.0; capacity],
            joint_positions: vec![vec![Vec2::ZERO; capacity]; joints],
            muscle_forces: vec![vec![0.0; capacity]; muscles],
            valid: 0,
            next: 0,
            first_time: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.valid = 0;
        self.next = 0;
        self.first_time = 0.0;
    }

    pub fn is_full(&self) -> bool {
        self.next >= self.capacity
    }

    pub fn should_record_new_sample(&self, time: f32) -> bool {
        let target =
            self.first_time + self.next as f32 * (1.0 / SAMPLES_PER_SECOND as f32) - 0.006_666_667;
        time - target > 0.0
    }

    pub fn begin_recording_sample(&mut self, time: f32) {
        if self.next < self.capacity {
            if self.next == 0 {
                self.first_time = time;
            }
            self.timestamps[self.next] = time - self.first_time;
        }
    }

    pub fn record_joint_position(&mut self, joint: usize, position: Vec2) {
        if self.next < self.capacity {
            if let Some(row) = self.joint_positions.get_mut(joint) {
                row[self.next] = position;
            }
        }
    }

    pub fn record_muscle_force(&mut self, muscle: usize, force: f32) {
        if self.next < self.capacity {
            if let Some(row) = self.muscle_forces.get_mut(muscle) {
                row[self.next] = force;
            }
        }
    }

    pub fn end_recording_sample(&mut self) {
        self.next += 1;
        if self.valid < self.capacity {
            self.valid += 1;
        }
    }

    pub fn to_movement_data(&self) -> MovementData {
        let n = self.valid;
        MovementData {
            timestamps: self.timestamps[..n].to_vec(),
            joint_positions: self
                .joint_positions
                .iter()
                .map(|row| row[..n].to_vec())
                .collect(),
            muscle_forces: self
                .muscle_forces
                .iter()
                .map(|row| row[..n].to_vec())
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fixed-step recorder must fill all 30 x duration samples of a
    /// generation, so gallery recordings made at high simulation speeds stay
    /// complete and correctly timed.
    #[test]
    fn fixed_step_recording_fills_a_ten_second_generation() {
        let mut recorder = Recorder::new(10, 1, 1);
        let mut clock = 0.0;
        for _ in 0..500 {
            clock += 0.02;
            if recorder.is_full() {
                break;
            }
            if recorder.should_record_new_sample(clock) {
                recorder.begin_recording_sample(clock);
                recorder.record_joint_position(0, Vec2::new(clock, 0.0));
                recorder.record_muscle_force(0, 1.0);
                recorder.end_recording_sample();
            }
        }
        assert_eq!(recorder.valid, 300);
        let movement = recorder.to_movement_data();
        assert_eq!(movement.timestamps.len(), 300);
        assert_eq!(movement.joint_positions[0].len(), 300);
        assert_eq!(movement.muscle_forces[0].len(), 300);
        let span = movement.timestamps[299] - movement.timestamps[0];
        let expected = 299.0 / SAMPLES_PER_SECOND as f32;
        assert!(
            (span - expected).abs() < 1.5 / SAMPLES_PER_SECOND as f32,
            "timestamp span {span} should be close to {expected}"
        );
    }
}

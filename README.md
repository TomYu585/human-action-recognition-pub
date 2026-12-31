# Video Action Recognition with Motion Features

This project explores whether motion search techniques from video coding can help a model recognize actions in video. It revisits my neural networks and deep learning course final project, taking a different approach to how the model gets its input and learns to recognize actions.

## Why I revisited the course project

Our course final project ended up relying on MediaPipe. I wanted to go deeper by building and training my own action recognition model. We also fell short of the accuracy target we had set, which gave me another reason to revisit the task.

## From frame appearance to motion

We started with ResNet50 and ResNet50V2 as feature extractors. Keras’s `TimeDistributed` wrapper applied the same extractor to each video frame independently and kept the resulting features in time order. I suspected that those features carried a lot of information about what each frame looked like, including details that could distract the model from the movement that defined the action. [Keras `TimeDistributed` documentation](https://keras.io/api/layers/recurrent_layers/time_distributed/)

MediaPipe’s pose approach inspired the next step. It tracks 33 body landmarks across video frames, so their changing positions provide a way to describe movement. That made me wonder whether I could train an action recognition model on features derived directly from changes between frames, without first identifying body landmarks. [MediaPipe Pose Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)

My experience with H.264, H.265, and FFmpeg gave me a way to try that idea. Video encoders use motion search to find where similar blocks appear in a reference frame. In this project, I use the estimated displacements between frames as features for training an action recognition model.

I also wanted to learn a new programming language through the project, so I chose Rust to implement the motion feature extractor.

## Dataset and action classes

I kept the same nine classes we used in our course final project to explore how well a model can recognize the same movements from motion features. Eight classes use video clips from [UCF101](https://www.crcv.ucf.edu/data/UCF101.php).

- `BodyWeightSquats`
- `Lunges`
- `PushUps`
- `WallPushups`
- `PullUps`
- `HandstandPushups`
- `JumpingJack`
- `JumpRope`

For the ninth class, `NoAction`, I use clips my teammate collected from YouTube for our course final project. These clips show none of the eight actions listed above.

## Where to start

- **`demo/`** is the quickest way to see the recognizer in action. The Python demo pairs live or recorded video with a view of the extracted features and displays the predicted action, model confidence, and latency. Start with the demo README for setup and usage.
- **`motion-feature-extraction/`** contains the Rust code that turns video frames into motion features. Start with its README for an explanation of the algorithms in `v0.1.0`.
- **`notebooks/`** follows what happens after feature extraction. The notebooks show how the motion features are used to train and evaluate action recognition models.

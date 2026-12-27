import { type ComponentProps } from 'react';
import { type Room } from 'livekit-client';
import { useEnsureRoom, useStartAudio } from '@livekit/components-react';
import { Button, type ButtonProps } from '@/components/ui/button';

export interface StartAudioButtonProps extends ComponentProps<'button'> {
  size?: ButtonProps['size'];
  variant?: ButtonProps['variant'];
  room?: Room;
  label: string;
}

export function StartAudioButton({
  size = 'default',
  variant = 'outline',
  label,
  room,
  className,
  ...props
}: StartAudioButtonProps) {
  const roomEnsured = useEnsureRoom(room);
  const { mergedProps } = useStartAudio({ room: roomEnsured, props });

  return (
    <Button size={size} variant={variant} {...props} {...mergedProps} className={className}>
      {label}
    </Button>
  );
}

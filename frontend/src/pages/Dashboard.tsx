import { Hero } from '@/components/dashboard/Hero';
import { InputMethods } from '@/components/dashboard/InputMethods';
import { MaskConditions } from '@/components/dashboard/MaskConditions';
import { ModelInfo } from '@/components/dashboard/ModelInfo';
import { Pipeline } from '@/components/dashboard/Pipeline';

export default function Dashboard() {
  return (
    <div className="space-y-12">
      <Hero />
      <InputMethods />
      <MaskConditions />
      <ModelInfo />
      <Pipeline />
    </div>
  );
}

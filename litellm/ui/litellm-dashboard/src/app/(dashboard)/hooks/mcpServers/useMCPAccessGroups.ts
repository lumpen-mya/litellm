import { useQuery } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";
import { fetchMCPAccessGroups } from "@/components/networking";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
const mcpAccessGroupsKeys = createQueryKeys("mcpAccessGroups");

export const useMCPAccessGroups = () => {
  const controlPlane = useControlPlane();
  const { accessToken } = useAuthorized();
  return useQuery<string[]>({
    queryKey: mcpAccessGroupsKeys.list({}),
    queryFn: async () => await fetchMCPAccessGroups(accessToken!),
    enabled: !controlPlane && Boolean(accessToken),
  });
};
